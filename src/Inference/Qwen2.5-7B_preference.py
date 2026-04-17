import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# ==================== 配置 ====================
MODEL_PATH = "/data1/lyxin/Qwen2.5-7B-Instruct"
INPUT_FILE = "/data1/lyxin/data/data.jsonl"          # 请替换为你的输入文件路径
OUTPUT_FILE = "/data1/lyxin/data/preference_dataset.jsonl"
NUM_SAMPLES = 7000                       # 提取前 7000 条

# 生成参数（用于 rejected 回复）
GENERATION_CONFIG = {
    "max_new_tokens": 4096,
    "temperature": 1.0,                  # 较高温度增加多样性
    "top_p": 0.9,
    "do_sample": True,
    "eos_token_id": None,                # 会在 tokenizer 中自动设置
    "pad_token_id": None,                # 会在 tokenizer 中自动设置
}

# ==================== 加载模型 ====================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

# 设置 pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

GENERATION_CONFIG["eos_token_id"] = tokenizer.eos_token_id
GENERATION_CONFIG["pad_token_id"] = tokenizer.pad_token_id

# ==================== 辅助函数 ====================
def build_prompt(instruction, input_text):
    """
    构建 Qwen2.5 的对话 prompt。
    根据 Qwen2.5 官方格式，使用 <|im_start|> 和 <|im_end|> 标记。
    """
    # 如果 input 存在且非空，则组合 instruction 和 input
    if input_text and input_text.strip():
        user_content = f"{instruction}\n{input_text}"
    else:
        user_content = instruction

    # 构建完整的对话 prompt
    prompt = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
    return prompt

def generate_rejected(prompt):
    """
    根据 prompt 生成 rejected 回复。
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **GENERATION_CONFIG
        )
    # 解码生成的文本，只保留新生成的部分
    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    rejected = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return rejected.strip()

# ==================== 处理数据 ====================
data_to_process = []
print(f"正在读取 {INPUT_FILE}，提取前 {NUM_SAMPLES} 条...")
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= NUM_SAMPLES:
            break
        try:
            data_to_process.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"跳过第 {i+1} 行，JSON 解析错误: {e}")
            continue

print(f"成功加载 {len(data_to_process)} 条数据，开始生成 rejected 回复...")

# 打开输出文件
with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
    for idx, item in enumerate(tqdm(data_to_process, desc="生成中")):
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        chosen = item.get("output", "")

        # 跳过缺失字段的数据
        if not instruction or not chosen:
            print(f"跳过第 {idx+1} 条，缺少 instruction 或 output 字段")
            continue

        # 构建 prompt
        prompt = build_prompt(instruction, input_text)

        # 生成 rejected
        try:
            rejected = generate_rejected(prompt)
        except Exception as e:
            print(f"第 {idx+1} 条生成失败: {e}，使用空字符串代替")
            rejected = ""

        # 构造新记录
        new_item = {
            "instruction": instruction,
            "input": input_text,
            "chosen": chosen,
            "rejected": rejected
        }
        out_f.write(json.dumps(new_item, ensure_ascii=False) + "\n")

print(f"完成！结果已保存至 {OUTPUT_FILE}")