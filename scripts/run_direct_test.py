import json
import re
import torch
import pyarrow.parquet as pq
from io import BytesIO
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "models/Qwen2.5-VL-3B-Instruct"
DATA_PATH = "data/samples/test_600.jsonl"
RESULT_PATH = "results/direct_test_600.jsonl"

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

# 读取正式实验样本
with open(DATA_PATH, "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

# 加载三个类别的图像数据
tables = {}

for category in ["random", "popular", "adversarial"]:
    path = f"data/POPE/Full/{category}-00000-of-00001.parquet"
    tables[category] = pq.read_table(path, columns=["image"])

def load_image(sample):
    """根据样本类别和索引读取对应图像。 用法：load_image(sample)。"""
    category = sample["category"]
    index = sample["row_index"]
    image_data = tables[category]["image"][index].as_py()
    return Image.open(BytesIO(image_data["bytes"])).convert("RGB")

def predict(image, question):
    """输入图像和问题，获得模型的原始回答。 用法：predict(image, question)。"""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": question + " Answer yes or no."
                }
            ]
        }
    ]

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
    """将模型回答转换为yes、no或unknown。 用法：normalize_answer(answer)。"""
    match = re.match(r"\s*(yes|no)\b", answer.lower())
    return match.group(1) if match else "unknown"

# 执行批量推理并保存实验结果
correct = 0

with open(RESULT_PATH, "w", encoding="utf-8") as f:
    for i, sample in enumerate(samples, 1):
        image = load_image(sample)
        raw_answer = predict(image, sample["question"])
        prediction = normalize_answer(raw_answer)

        is_correct = prediction == sample["answer"]
        correct += int(is_correct)

        result = {
            **sample,
            "raw_answer": raw_answer,
            "prediction": prediction,
            "correct": is_correct
        }

        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()

        print(
            f"[{i}/{len(samples)}] "
            f"预测: {prediction} | "
            f"标准答案: {sample['answer']} | "
            f"正确: {is_correct}"
        )

# 计算并输出准确率
accuracy = correct / len(samples)

print("\n实验完成")
print(f"正确数量: {correct}/{len(samples)}")
print(f"准确率: {accuracy:.2%}")
print(f"结果文件: {RESULT_PATH}")
