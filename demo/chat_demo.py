from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time


def main():
    model_path = "/Library/MyFolder/Models/codegeex4-all-9b"

    print("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print("加载模型中...")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"当前设备: {device}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16  # ✅ 改为 float16 提高效率
    ).to(device)  # ✅ 把模型放到 GPU

    model.eval()

    # 输入文本
    prompt = "你好，介绍一下你自己？"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)  # ✅ 把输入放到 GPU

    print("开始生成...")
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,  # 你可以根据实际场景调小或调大
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id
        )
    end = time.time()

    # 打印结果
    print("模型回复：")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print(f"生成耗时：{round(end - start, 2)} 秒")


if __name__ == "__main__":
    main()