#!/usr/bin/env python3
"""
使用 OpenAI GPT-4o-mini API 判断两个回复哪个更好，并统计模型选择率。
输入：JSONL 文件，每行包含 instruction, input, reference, response_A, response_B 字段
输出：带判决结果的 JSONL 文件 + 统计报告
"""

import json
import os
import time
from typing import Dict, List, Optional, Tuple
from openai import OpenAI
from tqdm import tqdm

# ================== 配置区域（请在此处修改） ==================
OPENAI_API_KEY = "sk-D9R1rfLCsoo0hUwy7f2337Ef403744D181BcB3Cc2cFb294f"   # 你的 OpenAI API Key
INPUT_FILE = "/data1/lyxin/data/dpo_hunyuan_benchmark_supp.jsonl" # 输入 JSONL 文件路径
OUTPUT_FILE = "/data1/lyxin/data/judged_dpo_hunyuan_benchmark_supp_gpt.jsonl"             # 输出带判决结果的 JSONL 文件路径
STATS_FILE = "/data1/lyxin/data/stats_dpo_hunyuan_benchmark_supp_gpt.txt"                         # 统计报告输出路径
MODEL = "gpt-4o-mini"                          # 使用的模型名称
TEMPERATURE = 0                                # 温度参数
MAX_RETRIES = 3                                  # API 调用最大重试次数
RETRY_DELAY = 2                                  # 重试间隔（秒）
SLEEP_BETWEEN_CALLS = 0.5                        # 每次调用后等待时间（秒），避免速率限制
# ========================================================

# OpenAI 默认 API 地址，无需修改
OPENAI_BASE_URL = "https://api.ai-gaochao.cn/v1"  # 如果使用代理或自定义地址，可设置为相应 URL

# 系统提示（可选，用于稳定输出）
SYSTEM_PROMPT = """你是一个公正的文本评估助手。请根据用户提供的指令、输入和参考答案，判断两个回答（A 和 B）哪个更好。
只输出以下格式之一：A、B、平局。不要输出任何其他内容。"""

def build_prompt(instruction: str, input_text: str, reference: str, response_a: str, response_b: str) -> str:
    """构建发送给模型的用户 prompt，包含参考答案"""
    prompt = f"""请评估以下两个回答，判断哪个更好。输出格式：只输出 "A"、"B" 或 "平局"。

评估标准：
1. **正确性**：回答与参考答案是否一致，有无事实错误。
2. **信息完整度**：是否涵盖了参考答案中的关键信息点。
3. **与问题相关性**：是否紧扣用户指令和输入。
4. **表达清晰度**：语言是否流畅、逻辑是否清晰。
5. **严格遵循指令**：是否按照要求格式或约束作答。

[指令]
{instruction}

[输入]
{input_text}

[参考答案]
{reference}

[回答 A]
{response_a}

[回答 B]
{response_b}

你的选择："""
    return prompt

def parse_judgment(response_text: str) -> Optional[str]:
    """从模型响应中解析出选择结果（A/B/平局）"""
    text = response_text.strip().lower()
    if "平局" in text or "tie" in text:
        return "tie"
    if "a" in text and "b" not in text:
        return "A"
    if "b" in text and "a" not in text:
        return "B"
    # 更宽松的匹配
    if text.startswith("a"):
        return "A"
    if text.startswith("b"):
        return "B"
    # 如果无法判断，记录为 None
    return None

def call_openai_api(client: OpenAI, prompt: str, model: str, temperature: float,
                      max_retries: int, retry_delay: int) -> Optional[str]:
    """调用 OpenAI API，带重试机制，返回模型的原始输出文本"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=10,  # 只需要短输出
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"API 调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            else:
                return None

def process_file() -> Tuple[Dict[str, int], List[Dict]]:
    """
    处理整个 JSONL 文件，使用全局配置中的参数。
    返回 (统计字典, 带判决结果的原始数据列表)
    """
    # 初始化客户端
    if not OPENAI_API_KEY:
        raise ValueError("请在代码中设置 OPENAI_API_KEY")
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

    # 读取数据
    data = []
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    # 处理每条数据
    results = []
    stats = {"A": 0, "B": 0, "tie": 0, "error": 0}
    total = len(data)

    with tqdm(total=total, desc="评估进度") as pbar:
        for idx, item in enumerate(data):
            # 提取字段（增加 reference）
            instruction = item.get("instruction", "")
            input_text = item.get("input", "")
            reference = item.get("reference", "")   # 新增：参考答案
            response_a = item.get("response_A", "")
            response_b = item.get("response_B", "")

            # 跳过空回复
            if not response_a and not response_b:
                judgment = {"winner": None, "reason": "两个回复均为空"}
                stats["error"] += 1
                item["judgment"] = judgment
                results.append(item)
                pbar.update(1)
                continue

            # 构建 prompt（传入 reference）
            prompt = build_prompt(instruction, input_text, reference, response_a, response_b)

            # 调用 API
            output_text = call_openai_api(client, prompt, MODEL, TEMPERATURE,
                                            MAX_RETRIES, RETRY_DELAY)

            if output_text is None:
                judgment = {"winner": None, "reason": "API调用失败"}
                stats["error"] += 1
            else:
                winner = parse_judgment(output_text)
                if winner is None:
                    judgment = {"winner": None, "reason": f"无法解析模型输出: {output_text}"}
                    stats["error"] += 1
                else:
                    judgment = {"winner": winner, "reason": output_text}
                    stats[winner] += 1

            item["judgment"] = judgment
            results.append(item)

            pbar.update(1)
            time.sleep(SLEEP_BETWEEN_CALLS)  # 避免触发速率限制

    # 保存结果文件
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # 保存统计报告
    total_valid = stats["A"] + stats["B"] + stats["tie"]
    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        f.write("统计报告\n")
        f.write("=" * 40 + "\n")
        f.write(f"总样本数: {total}\n")
        f.write(f"有效评估数: {total_valid}\n")
        if total_valid > 0:
            f.write(f"选择 A: {stats['A']} ({stats['A']/total_valid*100:.2f}%)\n")
            f.write(f"选择 B: {stats['B']} ({stats['B']/total_valid*100:.2f}%)\n")
            f.write(f"平局: {stats['tie']} ({stats['tie']/total_valid*100:.2f}%)\n")
        else:
            f.write("选择 A: 0\n选择 B: 0\n平局: 0\n")
        f.write(f"评估失败: {stats['error']}\n")
        f.write("\n模型胜率（排除平局后）:\n")
        if stats["A"] + stats["B"] > 0:
            f.write(f"A 胜率: {stats['A']/(stats['A']+stats['B'])*100:.2f}%\n")
            f.write(f"B 胜率: {stats['B']/(stats['A']+stats['B'])*100:.2f}%\n")
        else:
            f.write("无有效胜负数据\n")

    # 打印到控制台
    print(f"\n处理完成，结果已保存到: {OUTPUT_FILE}")
    print(f"统计报告已保存到: {STATS_FILE}")
    print("\n统计摘要:")
    print(f"  总样本数: {total}")
    print(f"  有效评估: {total_valid}")
    if total_valid > 0:
        print(f"  A 胜: {stats['A']} ({stats['A']/total_valid*100:.2f}%)")
        print(f"  B 胜: {stats['B']} ({stats['B']/total_valid*100:.2f}%)")
        print(f"  平局: {stats['tie']} ({stats['tie']/total_valid*100:.2f}%)")
    else:
        print(f"  A 胜: 0\n  B 胜: 0\n  平局: 0")
    print(f"  失败: {stats['error']}")

    return stats, results

if __name__ == "__main__":
    process_file()