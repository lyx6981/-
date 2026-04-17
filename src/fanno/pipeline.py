from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from loguru import logger
from tqdm import tqdm

from fanno.config import FannoConfig, InferenceConfig
from fanno.evaluator import Evaluator
from fanno.strategies.response import build_response_strategy
from fanno.strategies.selection import random_judge, ucb_judge
from fanno.inference import run_inference
from fanno.template.seed_template import generate_seed_prompt  # 现在无需doc参数
from fanno.template.ucb_template import TD
from fanno.utils.data_utils import instruction_cleaning, load_jsonlines, save_jsonlines


class FannoPipeline:
    def __init__(self, config: FannoConfig):
        self.config = config
        self.inference_cfg: InferenceConfig = config.inference
        self.quality_strategy = self._build_quality_strategy()
        self.response_strategy = build_response_strategy(config)
        self._idx = 0
        config.files.run_dir.mkdir(parents=True, exist_ok=True)

    def _next_indices(self, count: int) -> range:
        idx_range = range(self._idx, self._idx + count)
        self._idx += count
        return idx_range

    def _format_instruction(self, item: Dict[str, Any]) -> str:
        if item.get("input"):
            return f"{item['instruction']}\n{item['input']}"
        return item["instruction"]

    def _attach_indices(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for item in data:
            if "idx" not in item:
                idx_range = self._next_indices(1)
                item["idx"] = idx_range.start
        return data

    def _build_quality_strategy(self):
        if self.config.pipeline.instruction_quality_strategy != "combined":
            raise ValueError(f"Unknown instruction quality strategy: {self.config.pipeline.instruction_quality_strategy}")
        return Evaluator(self.config)

    # ----------------------------------------------------------------- helpers
    def _generate_seeds(self, seed_num: int) -> List[Dict[str, Any]]:
        """
        修改点1：移除doc依赖，改为按指定数量生成种子指令
        seed_num: 要生成的种子指令数量
        """
        if self.config.pipeline.seed_gen_strategy != "tagging":
            raise ValueError(f"Unknown seed strategy: {self.config.pipeline.seed_gen_strategy}")

        prompts: List[str] = []
        # 不再依赖doc，直接生成指定数量的seed prompt
        for _ in tqdm(range(seed_num), desc="Seed prompts", leave=False):
            new_prompts = generate_seed_prompt()  # 修改点2：调用时不再传doc参数
            prompts += new_prompts
        # prompts = generate_seed_prompt(seed_num)  # 一次性生成指定数量的prompt

        gen_results = instruction_cleaning(
            run_inference(prompts, config=self.inference_cfg, template_type="direct")
        )
        gen_instruction = [part[0] for part in gen_results]
        gen_input = [part[1] for part in gen_results]

        seeds = [
            {
                "instruction": instruction,
                "input": input,
                "value": 0.0,
                # 修改点3：移除doc字段（无原始文档）
                "cnt": 0,
            }
            for instruction, input in zip(gen_instruction, gen_input)  # 修改点4：不再遍历doc
        ]
        return seeds

    def _think_prompts(self, aug_num: int, seeds: List[Dict[str, Any]]) -> List[str]:
        """
        修改点5：移除doc依赖，改为按指定数量生成增强用prompt
        aug_num: 要增强的指令数量
        """
        if self.config.pipeline.think_diff_strategy == "random":
            few_shots_list = random_judge(seed=self.config.inference.seed, seeds=seeds, top_k=3, N=aug_num)
        else:
            few_shots_list = ucb_judge(
                seeds, top_k=3, N=aug_num, model_name=self.inference_cfg.model_name_or_path
            )

        cut_num = 100
        for few_shots in few_shots_list:
            for i, few_shot in enumerate(few_shots):
                temp_instruction = few_shot["instruction"].split()
                if len(temp_instruction) > cut_num:
                    few_shots[i]["instruction"] = " ".join(temp_instruction[:cut_num])

        few_shots_list = [tuple(few_shot["instruction"] for few_shot in few_shots) for few_shots in few_shots_list]
        prompts_list = []
        # 修改点6：不再依赖原始doc，直接为每个增强样本生成prompt
        for (seed1, seed2, seed3) in few_shots_list:
            # 修改点7：TD模板如果依赖text（原doc），这里改为空字符串或自定义默认值
            prompts_list.append(TD(seed1=seed1, seed2=seed2, seed3=seed3))
        return prompts_list

    def _augment_instructions(self, aug_num: int, seeds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        修改点8：移除doc依赖，改为按指定数量增强指令
        aug_num: 要生成的增强指令数量
        """
        if self.config.pipeline.ins_aug_strategy != "ucb":
            raise ValueError(f"Unknown instruction augmentation strategy: {self.config.pipeline.ins_aug_strategy}")
        prompts = self._think_prompts(aug_num, seeds)
        if prompts:
            logger.debug(f"prompts: {prompts[0]}")
        gen_results = instruction_cleaning(
            run_inference(prompts, config=self.inference_cfg, template_type="direct")
        )
        gen_instruction = [part[0] for part in gen_results]
        gen_input = [part[1] for part in gen_results]

        gen_data = [
            {
                "instruction": instruction,
                "input": input,
                # 修改点9：移除doc字段
                "value": 0.0,
                "cnt": 0,
            }
            for instruction, input in zip(gen_instruction, gen_input)  # 修改点10：不再遍历doc
        ]
        return gen_data

    # --------------------------------------------------------------------- seeds
    def seed_generate(self, seed_num: int) -> List[Dict[str, Any]]:
        """
        修改点11：改为接收种子数量，而非doc列表
        seed_num: 要生成的种子指令数量
        """
        seed_path = self.config.files.seed_path
        if seed_path.exists():
            logger.info(f"Seed cache hit at {seed_path}, skipping generation.")
            cached = load_jsonlines(seed_path)
            self._idx = max(item.get("idx", 0) for item in cached) + 1 if cached else 0
            return cached

        seeds = self._generate_seeds(seed_num)  # 修改点12：传入数量而非doc
        seeds = self._attach_indices(seeds)
        seeds = self.quality_strategy.evaluate(seeds, [])
        seeds = self.response_generate(seeds)
        save_jsonlines(seeds, seed_path)
        return seeds

    # ---------------------------------------------------------------- responses
    def response_generate(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not data:
            return data

        instructions = [self._format_instruction(item) for item in data]
        response_sets = self.response_strategy.generate(instructions)

        expanded: List[Dict[str, Any]] = []
        for base_item, resp_list in zip(data, response_sets):
            for resp in resp_list:
                base_copy = {k: v for k, v in base_item.items() if k != "idx"}
                new_item = {**base_copy, "output": resp}
                expanded.append(new_item)

        expanded = self._attach_indices(expanded)
        return expanded

    # --------------------------------------------------------- instruction aug
    def augment_instructions(self, aug_num: int, seeds: List[Dict[str, Any]], file_path: Path) -> List[Dict[str, Any]]:
        """
        修改点13：改为接收增强数量，而非doc列表
        aug_num: 要生成的增强指令数量
        """
        if file_path.exists():
            logger.info(f"Augment cache hit at {file_path}, skipping generation.")
            cached = load_jsonlines(file_path)
            self._idx = max(self._idx, max(item.get("idx", 0) for item in cached) + 1 if cached else self._idx)
            return seeds + cached

        instruction_gen = self._augment_instructions(aug_num, seeds)  # 修改点14：传入数量而非doc
        instruction_gen = self._attach_indices(instruction_gen)
        instruction_gen = self.quality_strategy.evaluate(instruction_gen, old_data=seeds)
        instruction_gen = self.response_generate(instruction_gen)
        save_jsonlines(instruction_gen, file_path)
        seeds += instruction_gen
        return seeds

    # --------------------------------------------------------------------- run
    def run(self) -> List[Dict[str, Any]]:
        """
        修改点15：核心run函数完全移除doc依赖，改为从配置读取数量参数
        """
        # 从配置读取关键数量参数（替代原有的doc相关逻辑）
        seed_num = self.config.pipeline.seed_num  # 新增配置：要生成的种子数量
        aug_window_num = self.config.pipeline.aug_window_num  # 新增配置：每个窗口增强的数量
        window_count = self.config.pipeline.window_count  # 新增配置：要执行的增强窗口数
        limit_size = self.config.pipeline.limit_size

        # 1. 生成种子指令（按数量生成，无doc）
        seeds = self.seed_generate(seed_num)
        
        # 2. 初始化进度条（按窗口数）
        progress = tqdm(total=window_count, desc="Augmenting", leave=True)
        
        # 3. 分窗口增强指令
        for idx in range(window_count):
            file_path = self.config.files.run_dir / f"ucb_aug_{idx}.jsonl"
            # 按指定数量增强指令
            seeds = self.augment_instructions(aug_window_num, seeds, file_path=file_path)
            
            # 超过数量上限则终止
            if len(seeds) > limit_size:
                break
            progress.update(1)
        progress.close()
        
        # 4. 保存最终结果
        save_jsonlines(seeds, self.config.files.final_data_path)
        return seeds


def run_pipeline(config_path: str | Path | None = None) -> List[Dict[str, Any]]:
    cfg = FannoConfig.from_yaml(config_path)
    pipeline = FannoPipeline(cfg)
    return pipeline.run()


__all__ = ["FannoPipeline", "run_pipeline"]