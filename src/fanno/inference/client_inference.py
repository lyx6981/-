from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Sequence, Tuple

import requests
from loguru import logger


def get_endpoints() -> dict:
    """
    获取各模型的端点配置，适配DeepSeek API
    """
    # DeepSeek官方API端点，支持不同模型
    deepseek_chat = [
        {"endpoints": "https://api.deepseek.com", "speed": 150, "model": "deepseek-chat"},
        {"endpoints": "https://api.deepseek.com", "speed": 200, "model": "deepseek-chat"},  # 模拟不同权重
    ]
    deepseek_coder = [
        {"endpoints": "https://api.deepseek.com", "speed": 150, "model": "deepseek-coder"},
    ]
    deepseek_llm = [
        {"endpoints": "https://api.deepseek.com", "speed": 150, "model": "deepseek-llm-7b-chat"},
        {"endpoints": "https://api.deepseek.com", "speed": 180, "model": "deepseek-llm-7b-chat"},
        {"endpoints": "https://api.deepseek.com", "speed": 200, "model": "deepseek-llm-67b-chat"},
    ]
    
    return {
        "deepseek-chat": deepseek_chat,
        "deepseek-coder": deepseek_coder,
        "deepseek-llm-7b-chat": deepseek_llm,
        "deepseek-llm-67b-chat": deepseek_llm,
    }


def select_endpoint(model_name: str) -> dict:
    """
    根据模型名称选择权重随机的端点配置
    """
    deepseek_endpoints = get_endpoints()
    # 处理模型名称匹配，兼容不同写法
    matched_key = next((k for k in deepseek_endpoints.keys() if model_name in k), None)
    if not matched_key:
        raise ValueError(f"不支持的模型名称: {model_name}，支持的模型有: {list(deepseek_endpoints.keys())}")
    
    entries = deepseek_endpoints[matched_key]
    candidates = [e for e in entries if e.get("speed", 0) > 0 and e.get("endpoints")]
    if not candidates:
        raise ValueError(f"没有找到可用的{model_name}模型端点")
    
    weights = [e["speed"] for e in candidates]
    chosen = random.choices(candidates, weights=weights, k=1)[0]
    return chosen


def get_client(
    model_name: str = "deepseek-chat",
    api_key: str = "YOUR_API_KEY",
    max_retries: int = 5,
) -> Tuple[dict, str]:
    """
    获取DeepSeek API客户端配置（替代原AzureOpenAI客户端）
    
    Args:
        model_name: 模型名称
        api_key: DeepSeek API密钥（必填）
        max_retries: 最大重试次数
    
    Returns:
        客户端配置字典, 选定的模型名称
    """
    if not api_key:
        raise ValueError("DeepSeek API密钥不能为空，请在调用时传入api_key参数")
    
    selected = select_endpoint(model_name)
    
    # 构造DeepSeek API请求配置
    client_config = {
        "base_url": selected["endpoints"],
        "api_key": api_key,
        "max_retries": max_retries,
        "timeout": 120,  # 请求超时时间
    }
    
    return client_config, selected["model"]



def client_parallel_inference(
    prompts: Sequence[str],
    model_name: str = "deepseek-chat",
    max_tokens: int = 4096,
    seed: int = 42,
    temperature: float = 0.0,
    api_key: str = "YOUR_API_KEY",
    max_retries: int = 3,
    workers: int = 8,
) -> List[str]:
    """
    并行调用DeepSeek API进行推理，带实时进度输出。
    """
    if not prompts:
        logger.warning("输入的prompts列表为空")
        return []
    
    total = len(prompts)
    logger.info(f"开始并行推理，共 {total} 条请求，工作线程数 {workers}")

    # 获取DeepSeek客户端配置
    client_config, resolved_model = get_client(
        model_name=model_name,
        api_key=api_key,
        max_retries=max_retries
    )
    logger.info(f"使用模型: {resolved_model}，端点: {client_config['base_url']}")
    
    def _infer(idx: int, prompt: str) -> Tuple[int, str]:
        """单条prompt的推理函数，带重试和日志"""
        url = f"{client_config['base_url']}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {client_config['api_key']}"
        }
        data = {
            "model": resolved_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "seed": seed,
            "temperature": temperature,
            "stream": False
        }
        
        for retry in range(client_config["max_retries"]):
            try:
                logger.debug(f"[{idx+1}/{total}] 开始请求 (尝试 {retry+1})")
                response = requests.post(
                    url=url,
                    headers=headers,
                    json=data,
                    timeout=client_config["timeout"]
                )
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                logger.info(f"[{idx+1}/{total}] 请求成功")  # 成功一条，打印信息
                return idx, content
            except Exception as e:
                logger.error(f"[{idx+1}/{total}] 推理失败 (尝试 {retry+1}): {str(e)}")
                if retry == client_config["max_retries"] - 1:
                    return idx, f"推理失败: {str(e)}"
                # 不加延迟直接重试（可根据需要添加sleep）
    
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
                idx, text = fut.result()  # result() 会抛出异常如果子任务抛出
                outputs[idx] = text
            except Exception as e:
                outputs[idx] = f"任务异常: {e}"
            completed += 1
            if completed % max(1, total // 10) == 0 or completed == total:
                logger.info(f"进度: {completed}/{total} ({completed/total*100:.1f}%)")
    
    # 统计成功数量（简单按是否以"推理失败"开头判断，可根据实际调整）
    success = sum(1 for o in outputs if o and not o.startswith("推理失败") and not o.startswith("任务异常"))
    logger.info(f"DeepSeek推理完成，模型: {resolved_model}，成功 {success}/{total} 条")
    return outputs



__all__ = ["client_parallel_inference", "get_client", "select_endpoint", "get_endpoints"]