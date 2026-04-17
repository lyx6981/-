from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

import numpy as np

from loguru import logger
from sentence_transformers import SentenceTransformer, util

from fanno.config import EvaluatorConfig, FannoConfig, InferenceConfig
from fanno.strategies.base import InstructionQualityStrategy
from fanno.template import eval_template
from fanno.inference import run_inference
# from fanno.utils.metrics import InstructionMetrics
import torch
from collections import defaultdict
from typing import List, Dict, Any


class Evaluator(InstructionQualityStrategy):
    """Evaluate, filter, and diversify generated instructions.（中文指令专用版）"""

    def __init__(self, config: FannoConfig):
        super().__init__(name="combined_quality")
        self.config = config
        self.inference_cfg: InferenceConfig = config.inference
        self.ev_cfg: EvaluatorConfig = config.evaluator
        # self.metric_helper = InstructionMetrics(config.inference, config.metrics)
        # ===== 中文适配：默认更适合中文的模型 =====
        # model_name = self.ev_cfg.encode_model_path or "thenlper/gte-small"
        # self.encoder = SentenceTransformer(model_name, trust_remote_code=True).to(self.ev_cfg.device)

    def _log_stats(self, values: Sequence[int]) -> None:
        if not values:
            return
        p95, p5 = np.percentile(values, 95), np.percentile(values, 5)
        mean, med = np.mean(values), np.median(values)
        logger.info("Length stats - p95: {:.2f}, p5: {:.2f}, mean: {:.2f}, median: {:.2f}".format(p95, p5, mean, med))

    def hard_filter(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # ===== 中文适配：删掉英文关键词，改用中文无效指令关键词 =====
        # 中文低质量指令关键词
        cn_bad_keywords = [
            "抱歉", "我不知道", "无法回答", "最近", "现在", "今天", "昨天", "明天", "近期"
        ]
        key_words = cn_bad_keywords

        # ===== 中文适配：长度按「字符数」统计，而不是英文 split() =====
        lengths = [len(item["instruction"]) for item in data]
        self._log_stats(lengths)

        remaining_data = []
        for item in data:
            instruction = item["instruction"].strip()

            # 空指令
            if len(instruction) == 0:
                continue

            # ===== 中文适配：允许中文字符，去掉纯ASCII检查 =====
            # if not all(ord(c) < 128 for c in instruction):
            #     continue

            # ===== 中文适配：太短的中文指令过滤 =====
            if len(instruction) < 3:
                continue
            # 太短又没有正常结束标点
            if len(instruction) < 6 and instruction[-1] not in ["。", "？", "！", ".", "?"]:
                continue

            # 包含垃圾关键词
            if any(re.search(key, instruction, re.IGNORECASE) for key in key_words):
                continue

            # ===== 中文适配：检查是否包含「有效中文字符」 =====
            has_chinese = any(u'\u4e00' <= c <= u'\u9fff' for c in instruction)
            if not has_chinese:
                continue  # 纯英文/符号，过滤

            # ===== 中文适配：字母比例检查改为「有效汉字比例」 =====
            chinese_char_count = sum(1 for c in instruction if u'\u4e00' <= c <= u'\u9fff')
            total_char_count = len(instruction)
            if chinese_char_count < total_char_count * 0.3:  # 汉字占比太低
                continue

            remaining_data.append(item)

        logger.info(
            "Hard filter ratio: {:.2%}, remain ratio: {:.2%}".format(
                1 - len(remaining_data) / len(data) if data else 0, len(remaining_data) / len(data) if data else 0
            )
        ) if data else None
        return remaining_data


    def get_keywords(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not data:
            return []

        # 1. 构造 prompts（使用优化后的 diversity_eval）
        instructions = [item["instruction"] for item in data]
        prompts = [eval_template.diversity_eval(inst) for inst in instructions]  # 确保 eval_template 已更新

        # 2. 批量推理
        try:
            raw_outputs = run_inference(
                prompts,
                config=self.inference_cfg,
                template_type="direct",
                score=False
            )
            # print(raw_outputs)
        except Exception as e:
            logger.error(f"批量生成关键词失败: {e}")
            raw_outputs = [""] * len(prompts)

        # 3. 解析每个输出，提取4个关键词
        keywords_list = []
        for raw in raw_outputs:
            if not isinstance(raw, str):
                raw = str(raw) if raw is not None else ""

            # 步骤1：按 "###" 分割，取第一个非空部分
            parts_by_hash = raw.split("###")
            first_part = parts_by_hash[0].strip() if parts_by_hash else ""

            # 步骤2：按逗号分割
            raw_keywords = first_part.split(',')

            # 步骤3：清洗每个关键词
            cleaned = []
            for kw in raw_keywords:
                # 去除首尾空白
                kw = kw.strip()
                # 移除可能的残留符号：单引号、双引号、句号等（根据需要增减）
                kw = kw.strip("'\".。！!?？")
                if kw:  # 保留非空
                    cleaned.append(kw)

            # 如果不足4个，尝试从后续 ### 部分补充（可选）
            if len(cleaned) < 4 and len(parts_by_hash) > 1:
                for part in parts_by_hash[1:]:
                    extra_kw = [k.strip().strip("'\".。！!?？") for k in part.split(',') if k.strip()]
                    cleaned.extend(extra_kw)
                    if len(cleaned) >= 4:
                        break

            # 只取前4个（若超过则截断，若不足则保留现有）
            cleaned = cleaned[:4]
            while len(cleaned) < 4:
                cleaned.append("")

            keywords_list.append(cleaned)

        # 4. 构建结果
        result = []
        for item, kw in zip(data, keywords_list):
            new_item = item.copy()
            new_item["keywords"] = kw
            result.append(new_item)

        success_count = sum(1 for kw in keywords_list if kw)
        logger.info(f"关键词生成完成：成功 {success_count}/{len(data)} 条")
        return result
     

    def diversity_filter(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        clusters = defaultdict(list)

        for idx, item in enumerate(data):
            instruction = item.get("instruction", "")
            keywords = item.get("keywords", [])
            if not instruction:
                logger.warning(f"第{idx+1}条数据缺少instruction字段，已跳过")
                continue
            if not keywords:
                logger.warning(f"第{idx+1}条数据keywords为空，仍将参与聚类")  # 可选

            # 聚类键：排序后的元组（顺序无关，允许重复）
            key = tuple(sorted(keywords))
            clusters[key].append(item)

            # if (idx + 1) % 10 == 0:
            #     logger.info(f"已处理 {idx+1}/{len(data)} 条数据")

        logger.info(f"聚类完成，共形成 {len(clusters)} 个类别")

        selected_data = []
        for items in clusters.values():
            longest = max(items, key=lambda x: len(x.get("instruction", "")))
            selected_data.append(longest)

        logger.info(f"共选取 {len(selected_data)} 条数据")
        if data:
            logger.info(f"Diversity filter ratio: {1 - len(selected_data)/len(data):.2%}, "
                        f"remain ratio: {len(selected_data)/len(data):.2%}")
        return selected_data


    def evaluate(self, new_data: List[Dict[str, Any]], old_data: List[Dict[str, Any]] | None = None) -> List[Dict[str, Any]]:
        old_data = old_data or []
        filtered = self.hard_filter(new_data)
        filtered = self.get_keywords(filtered)
        filtered = self.diversity_filter(filtered)
        if not filtered:
            return []
        return filtered  # self.diversity_filter(filtered, old_data)


__all__ = ["Evaluator"]