#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
分布式训练版 train.py (适配 trl 0.29.1)
- 支持多 GPU 分布式训练
- 使用本地 completion-only collator（因为内置 collator 不可用）
- 正确匹配 response 模板，确保 loss 计算
"""

import os
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    HfArgumentParser,
    BitsAndBytesConfig,
)
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer

# 日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ScriptArguments:
    # 基本路径与 I/O
    model_name: str = "/data1/lyxin/Hunyuan-1.8B-Pretrain"
    dataset_path: str = "/data1/lyxin/data/data.jsonl"
    output_dir: str = "/data1/lyxin/sft_lora_hunyuan"

    # 训练超参
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    max_seq_length: int = 8192
    num_train_epochs: int = 3
    logging_steps: int = 50
    save_steps: int = 500
    warmup_steps: int = 0
    weight_decay: float = 0.01

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1

    # QLoRA
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"

    # 其它
    use_flash_attention: bool = False
    response_template: str = "### Response:\n"    # 必须与数据中完全一致（含换行）
    instruction_template: str = "### Instruction:\n"
    input_template: str = "### Input:\n"
    seed: int = 42


def create_prompt_format_fn(instruction_template: str, input_template: str, response_template: str):
    """
    将样本转换为完整文本（prompt + response）
    注意：模板已自带换行，不再额外添加
    """
    def format_func(example: Dict[str, Any]) -> str:
        instruction = example.get("instruction", "").strip()
        input_text = example.get("input", "").strip()
        output = example.get("output", "").strip()

        if input_text:
            prompt = (
                f"{instruction_template}{instruction}\n"
                f"{input_template}{input_text}\n"
                f"{response_template}"
            )
        else:
            prompt = f"{instruction_template}{instruction}\n{response_template}"

        return prompt + output

    return format_func


class CompletionOnlyCollator:
    """本地 completion-only collator，使用滑动窗口匹配 response 起始 token 序列"""
    def __init__(self, tokenizer, response_template: str, max_length: int):
        self.tokenizer = tokenizer
        self.response_token_ids = tokenizer.encode(response_template, add_special_tokens=False)
        self.max_length = max_length
        logger.info(f"Response token IDs: {self.response_token_ids}")
        # 可选：打印一个样本来验证
        # sample_text = "### Response:\nHello"
        # print("Sample encoding:", tokenizer.encode(sample_text, add_special_tokens=False))

    def __call__(self, examples):
        # 提取文本列表
        texts = []
        for ex in examples:
            if isinstance(ex, str):
                texts.append(ex)
            elif isinstance(ex, dict) and "text" in ex:
                texts.append(ex["text"])
            else:
                texts.append(str(ex))

        # 分词并截断/填充
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]
        labels = input_ids.clone()

        resp_len = len(self.response_token_ids)
        found_any = False
        for i in range(labels.size(0)):
            seq = labels[i].tolist()
            start_idx = -1
            # 滑动窗口匹配
            for pos in range(len(seq) - resp_len + 1):
                if seq[pos:pos+resp_len] == self.response_token_ids:
                    start_idx = pos
                    break
            if start_idx != -1:
                labels[i, :start_idx] = -100
                found_any = True
            else:
                # 未找到 marker，全部 mask
                labels[i, :] = -100
                if i == 0:
                    logger.warning(f"Response marker not found in sample {i}. "
                                   f"Expected token IDs {self.response_token_ids}. "
                                   f"First 100 tokens of sample: {seq[:100]}")

        if not found_any:
            logger.warning("No response marker found in any sample in this batch. Labels fully masked.")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_model_with_fallback(model_name: str, use_4bit: bool, bnb_config: Optional[BitsAndBytesConfig],
                             trust_remote_code: bool, use_flash_attention: bool):
    """
    弹性加载模型，支持 Flash Attention 回退
    """
    load_kwargs = {
        "trust_remote_code": trust_remote_code,
        "device_map": None,
    }
    if use_4bit and bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config

    if use_flash_attention:
        attempts = [
            {**load_kwargs, "use_flash_attention_2": True},
            {**load_kwargs},
        ]
    else:
        attempts = [load_kwargs]

    last_exc = None
    for kw in attempts:
        try:
            logger.info(f"Loading model with kwargs: {list(kw.keys())}")
            model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
            logger.info("Model loaded successfully.")
            return model
        except TypeError as e:
            logger.warning(f"TypeError: {e}, retrying without flash attention.")
            last_exc = e
            continue
        except Exception as e:
            logger.exception(f"Failed to load model: {e}")
            last_exc = e
            continue
    raise last_exc if last_exc is not None else RuntimeError("Unknown error loading model.")


def enable_gradient_checkpointing_safe(model):
    try:
        model.gradient_checkpointing_enable()
    except Exception:
        try:
            model.enable_gradient_checkpointing()
        except Exception:
            logger.warning("Could not enable gradient checkpointing.")


def main():
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]

    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1) tokenizer
    logger.info(f"Loading tokenizer from {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 2) 量化配置
    bnb_config = None
    if args.use_4bit:
        compute_dtype = getattr(torch, args.bnb_4bit_compute_dtype)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    # 3) 加载模型
    logger.info(f"Loading model from {args.model_name} (use_4bit={args.use_4bit}, flash_attention={args.use_flash_attention})")
    model = load_model_with_fallback(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
        bnb_config=bnb_config,
        trust_remote_code=True,
        use_flash_attention=args.use_flash_attention,
    )

    # 禁用 cache 并启用梯度检查点
    try:
        model.config.use_cache = False
    except Exception:
        pass
    enable_gradient_checkpointing_safe(model)

    if args.use_4bit:
        logger.info("Preparing model for kbit training.")
        model = prepare_model_for_kbit_training(model)

    # 4) 加载数据集并格式化
    logger.info(f"Loading dataset from {args.dataset_path}")
    dataset = load_dataset("json", data_files=args.dataset_path, split="train")

    formatting_func = create_prompt_format_fn(
        instruction_template=args.instruction_template,
        input_template=args.input_template,
        response_template=args.response_template,
    )

    logger.info("Formatting dataset -> creating 'text' column.")
    dataset = dataset.map(lambda ex: {"text": formatting_func(ex)}, remove_columns=dataset.column_names)

    # 5) LoRA 配置
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"],
    )

    # 计算 warmup_steps
    num_devices = torch.cuda.device_count()
    effective_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps * num_devices
    total_steps = (len(dataset) // effective_batch_size) * args.num_train_epochs
    warmup_steps = int(0.03 * total_steps) if args.warmup_steps == 0 else args.warmup_steps

    # 6) 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        remove_unused_columns=False,
        report_to="none",
        ddp_find_unused_parameters=False if num_devices > 1 else None,
    )

    # 7) Data collator
    collator = CompletionOnlyCollator(
        tokenizer=tokenizer,
        response_template=args.response_template,
        max_length=args.max_seq_length,
    )

    # 8) 初始化 SFTTrainer（旧版不支持 tokenizer 和 max_seq_length）
    logger.info("Initializing SFTTrainer (without tokenizer/max_seq_length).")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        peft_config=peft_config,
    )
    # 手动设置 tokenizer（某些操作可能需要）
    trainer.tokenizer = tokenizer

    # 调试：打印一个 batch 的 labels 查看 mask 情况
    logger.info("Checking labels mask on a sample batch...")
    sample_batch = next(iter(trainer.get_train_dataloader()))
    print("Sample input_ids shape:", sample_batch["input_ids"].shape)
    print("Sample labels (first sequence):", sample_batch["labels"][0])
    non_mask_count = (sample_batch["labels"][0] != -100).sum().item()
    print("Label values != -100:", non_mask_count)
    if non_mask_count == 0:
        logger.warning("All labels are -100! Training will not learn. Check response_template matching.")
        # 可选：打印前几个样本的原始文本前200字符
        sample_text = dataset[0]["text"][:500]
        logger.info(f"First sample text (first 500 chars):\n{sample_text}")
    else:
        logger.info("Labels masked correctly. Training should proceed normally.")

    # 9) 开始训练
    logger.info("Starting training...")
    trainer.train()

    # 10) 保存最终模型
    logger.info(f"Saving final model to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    logger.info("Training finished.")


if __name__ == "__main__":
    main()