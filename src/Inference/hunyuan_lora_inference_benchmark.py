import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def main():
    base_model_path = "/data1/lyxin/Hunyuan-1.8B-Pretrain"
    lora_path = "/data1/lyxin/sft_lora_hunyuan"  # 或 "/data1/lyxin/lora_hunyuan"
    input_jsonl = "/data1/lyxin/data/benchmark_supp.jsonl" # "/data1/lyxin/data/part1.jsonl"
    output_jsonl = "/data1/lyxin/data/benchmark_supp_sft.jsonl" # "/data1/lyxin/data/result.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    print("加载基础模型和分词器...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )

    print("加载 LoRA 权重...")
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    max_tokens = 4096

    print(f"读取输入文件: {input_jsonl}")
    with open(input_jsonl, 'r', encoding='utf-8') as f_in, \
         open(output_jsonl, 'w', encoding='utf-8') as f_out:

        for line_num, line in enumerate(f_in, start=1):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            instruction = data.get("instruction", "")
            input_text = data.get("input", "")
            # response_b = data.get("response_B", "")
            reference = data.get("output", "")

            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id
                )

            generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
            response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            result = {
                "instruction": instruction,
                "input": input_text,
                "reference": reference,
                "response_A": response,
                # "response_B": response_b
            }
            f_out.write(json.dumps(result, ensure_ascii=False) + '\n')

            if line_num % 10 == 0:
                print(f"已处理 {line_num} 条")

    print(f"处理完成！结果保存至: {output_jsonl}")

if __name__ == "__main__":
    main()