import json
import re
import torch
import pyarrow.parquet as pq
from io import BytesIO
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "models/Qwen2.5-VL-3B-Instruct"

# 加载模型和预处理器
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model.eval()
processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    use_fast=False
)

# 读取Direct Answer实验结果
with open("results/direct_test_600.jsonl", "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

# 加载图像数据
tables = {}
for category in ["random", "popular", "adversarial"]:
    path = f"data/POPE/Full/{category}-00000-of-00001.parquet"
    tables[category] = pq.read_table(path, columns=["image"])

def load_image(sample):
    """根据样本索引读取原始图像。 用法：load_image(sample)。"""
    data = tables[sample["category"]]["image"][
        sample["row_index"]
    ].as_py()
    return Image.open(BytesIO(data["bytes"])).convert("RGB")

def critique(image, question, initial_answer):
    """根据图像、问题和初始答案进行反思纠错。 用法：critique(image, question, initial_answer)。"""
    prompt = (
        f"Question: {question}\n"
        f"Your previous answer: {initial_answer}\n"
        "Review your previous answer carefully. "
        "Correct it if necessary. "
        "Answer only yes or no."
    )

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt}
        ]
    }]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False
        )

    return processor.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

def normalize_answer(answer):
    """将回答转换为统一格式。 用法：normalize_answer(answer)。"""
    match = re.match(r"\s*(yes|no)\b", answer.lower())
    return match.group(1) if match else "unknown"

correct = 0
fixed = 0
broken = 0

# 执行反思纠错实验
with open("results/critique_test_600.jsonl", "w", encoding="utf-8") as f:
    for i, sample in enumerate(samples, 1):
        image = load_image(sample)
        initial = sample["prediction"]

        raw_answer = critique(
            image, sample["question"], initial
        )
        final = normalize_answer(raw_answer)

        old_correct = initial == sample["answer"]
        new_correct = final == sample["answer"]

        correct += int(new_correct)
        fixed += int(not old_correct and new_correct)
        broken += int(old_correct and not new_correct)

        result = {
            **sample,
            "initial_prediction": initial,
            "critique_raw_answer": raw_answer,
            "prediction": final,
            "correct": new_correct
        }

        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()

        print(
            f"[{i}/{len(samples)}] "
            f"初始: {initial} | "
            f"反思后: {final} | "
            f"标准: {sample['answer']}"
        )

print("\n实验完成")
print(f"准确率: {correct / len(samples):.2%}")
print(f"成功纠错数量: {fixed}")
print(f"错误修改数量: {broken}")
