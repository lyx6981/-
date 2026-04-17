from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Sequence, Tuple

import requests
from loguru import logger


def client_parallel_inference(
    prompts: Sequence[str],
    model_name: str = "gpt-4o-mini",          # 参数保留但内部写死
    max_tokens: int = 4096,
    seed: int = 42,
    temperature: float = 0.0,
    api_key: str = "your-openai-api-key-here",  # 写死你的 API Key
    max_retries: int = 3,
    workers: int = 8,
) -> List[str]:
    """
    并行调用 OpenAI gpt-4o-mini API 进行推理，带实时进度输出。
    """
    if not prompts:
        logger.warning("输入的 prompts 列表为空")
        return []

    total = len(prompts)
    logger.info(f"开始并行推理，共 {total} 条请求，工作线程数 {workers}")

    # 写死 OpenAI 相关配置
    base_url = "https://api.ai-gaochao.cn/v1"
    resolved_model = "gpt-4o-mini"
    openai_api_key = "YOUR_API_KEY"  # 如果想完全写死，可以直接替换为 "sk-xxx"
    timeout = 120

    logger.info(f"使用模型: {resolved_model}，端点: {base_url}")

    def _infer(idx: int, prompt: str) -> Tuple[int, str]:
        """单条 prompt 的推理函数，带重试和日志"""
        url = f"{base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {openai_api_key}"
        }
        data = {
            "model": resolved_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "seed": seed,
            "temperature": temperature,
            "stream": False
        }

        for retry in range(max_retries):
            try:
                logger.debug(f"[{idx+1}/{total}] 开始请求 (尝试 {retry+1})")
                response = requests.post(
                    url=url,
                    headers=headers,
                    json=data,
                    timeout=timeout
                )
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                logger.info(f"[{idx+1}/{total}] 请求成功")
                return idx, content
            except Exception as e:
                logger.error(f"[{idx+1}/{total}] 推理失败 (尝试 {retry+1}): {str(e)}")
                if retry == max_retries - 1:
                    return idx, f"推理失败: {str(e)}"
                # 可根据需要增加延迟重试，这里不加延迟

    # 初始化输出列表
    outputs: List[str] = [""] * total
    completed = 0

    # 并行执行推理
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_infer, idx, prompt): idx for idx, prompt in enumerate(prompts)}
        logger.info(f"已提交所有 {total} 个任务，等待完成...")

        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                idx, text = fut.result()
                outputs[idx] = text
            except Exception as e:
                outputs[idx] = f"任务异常: {e}"
            completed += 1
            if completed % max(1, total // 10) == 0 or completed == total:
                logger.info(f"进度: {completed}/{total} ({completed/total*100:.1f}%)")

    # 统计成功数量
    success = sum(1 for o in outputs if o and not o.startswith("推理失败") and not o.startswith("任务异常"))
    logger.info(f"OpenAI 推理完成，模型: {resolved_model}，成功 {success}/{total} 条")
    return outputs


__all__ = ["client_parallel_inference"]