#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DPO 分布式训练脚本 (基于 trl 0.29.1)
- 支持多 GPU 分布式训练
- 使用偏好数据集 (instruction, input, chosen, rejected)
- 支持从 SFT 后的 LoRA 权重继续训练
- 支持 LoRA / QLoRA 与 Flash Attention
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
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training, PeftModel
# from transformers.convert_slow_tokenizers_checkpoints_to_fast import args
from trl import DPOTrainer
from trl import DPOConfig

# 日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ScriptArguments:
    # 基本路径与 I/O
    model_name: str = "/data1/lyxin/Hunyuan-1.8B-Pretrain"   # 基础模型路径
    lora_checkpoint: str = "/data1/lyxin/sft_lora_hunyuan"                     # 已训练的 LoRA 权重路径（SFT 输出）
    dataset_path: str = "/data1/lyxin/data/preference_dataset.jsonl"      # 偏好数据集路径
    output_dir: str = "/data1/lyxin/dpo_lora_hunyuan"

    # 训练超参
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-6          # DPO 通常使用较小的学习率
    max_length: int = 12288               # 最大总长度（prompt + chosen/rejected）
    max_prompt_length: int = 4096        # prompt 最大长度（截断 prompt 部分）
    num_train_epochs: int = 1
    logging_steps: int = 50
    save_steps: int = 500
    warmup_steps: int = 0
    weight_decay: float = 0.01

    # LoRA（如果从头训练 LoRA 时使用）
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    dpo_use_peft: bool = True            # 是否使用 LoRA（如果未指定 lora_checkpoint 且此项为 True，则新建 LoRA）

    # QLoRA
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"

    # DPO 特有参数
    beta: float = 0.1                    # DPO 温度参数
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"           # 可选 "sigmoid" 或 "hinge"

    # 其它
    use_flash_attention: bool = False
    response_template: str = "### Response:\n"    # 模型输出时应包含的标记
    instruction_template: str = "### Instruction:\n"
    input_template: str = "### Input:\n"
    seed: int = 42


def format_prompt(instruction: str, input_text: str, instruction_template: str, input_template: str) -> str:
    """
    根据 instruction 和 input 构建 prompt（不包含 response_template）
    """
    instruction = instruction.strip()
    input_text = input_text.strip() if input_text else ""
    if input_text:
        prompt = f"{instruction_template}{instruction}\n{input_template}{input_text}\n"
    else:
        prompt = f"{instruction_template}{instruction}\n"
    return prompt


def format_response(response_text: str, response_template: str) -> str:
    """
    将响应内容加上 response_template，作为模型的完整输出
    """
    return f"{response_template}{response_text.strip()}"


def convert_to_dpo_format(example: Dict[str, Any],
                          instruction_template: str,
                          input_template: str,
                          response_template: str) -> Dict[str, str]:
    """
    将原始样本转换为 DPO 所需的三列：prompt, chosen, rejected
    """
    prompt = format_prompt(example["instruction"], example.get("input", ""),
                           instruction_template, input_template)
    chosen = format_response(example["chosen"], response_template)
    rejected = format_response(example["rejected"], response_template)
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }


def load_model_with_fallback(model_name: str, use_4bit: bool, bnb_config: Optional[BitsAndBytesConfig],
                             trust_remote_code: bool, use_flash_attention: bool):
    """
    弹性加载模型，支持 Flash Attention 回退（与 SFT 代码一致）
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
    # 设置最大长度，DPOTrainer 会使用该值
    tokenizer.model_max_length = 12288   # 根据模型实际能力调整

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

    # 3) 加载基础模型
    logger.info(f"Loading base model from {args.model_name} (use_4bit={args.use_4bit}, flash_attention={args.use_flash_attention})")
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

    # 如果使用 QLoRA，先准备模型（在加载 LoRA 之前）
    if args.use_4bit:
        logger.info("Preparing model for kbit training.")
        model = prepare_model_for_kbit_training(model)

    # 4) 处理 LoRA：优先加载已有权重，否则新建配置
    peft_config = None
    if args.lora_checkpoint:
        # 加载已训练的 LoRA 权重（SFT 输出）
        logger.info(f"Loading LoRA weights from {args.lora_checkpoint}")
        model = PeftModel.from_pretrained(model, args.lora_checkpoint, is_trainable=True)
        # 注意：此时 model 已经是 PeftModel，DPOTrainer 不应再应用新的 peft_config
        peft_config = None
    else:
        # 未提供已有权重，如果需要 LoRA 则新建配置
        if args.dpo_use_peft:
            peft_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                target_modules=["q_proj", "v_proj"],
            )
            logger.info(f"Creating new LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
        else:
            logger.info("No LoRA used (full fine-tuning).")
            peft_config = None

    # 5) 加载并转换数据集
    logger.info(f"Loading preference dataset from {args.dataset_path}")
    dataset = load_dataset("json", data_files=args.dataset_path, split="train")

    logger.info("Converting dataset to DPO format (prompt, chosen, rejected)")
    dataset = dataset.map(
        lambda ex: convert_to_dpo_format(ex,
                                         instruction_template=args.instruction_template,
                                         input_template=args.input_template,
                                         response_template=args.response_template),
        remove_columns=dataset.column_names
    )

    # 可选：打印一条转换后的数据检查
    logger.info(f"Sample after conversion: {dataset[0]}")

    # 6) 训练参数
    num_devices = torch.cuda.device_count()
    effective_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps * num_devices
    total_steps = (len(dataset) // effective_batch_size) * args.num_train_epochs
    warmup_steps = int(0.03 * total_steps) if args.warmup_steps == 0 else args.warmup_steps

    dpo_config = DPOConfig(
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
        # DPO 特有参数
        beta=args.beta,
        label_smoothing=args.label_smoothing,
        loss_type=args.loss_type,
        # 不再包含 max_length, max_prompt_length
    )

    # 7) 初始化 DPOTrainer
    logger.info("Initializing DPOTrainer...")
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        # 不再传递 max_length, max_prompt_length
    )
    
    # 8) 开始训练
    logger.info("Starting DPO training...")
    dpo_trainer.train()

    # 9) 保存最终模型（包括 LoRA 权重，如果使用了 LoRA）
    logger.info(f"Saving final model to {args.output_dir}")
    dpo_trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    logger.info("DPO training finished.")


if __name__ == "__main__":
    main()