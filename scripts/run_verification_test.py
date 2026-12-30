import argparse
import json
import re
import torch
import pyarrow.parquet as pq
from io import BytesIO
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# 可选的节省调用模式单独写文件，保留完整实验结果。
parser = argparse.ArgumentParser()
parser.add_argument("--negative-only", action="store_true", help="仅验证初答为否的题")
args = parser.parse_args()
suffix = "_negative" if args.negative_only else ""

MODEL_PATH = "models/Qwen2.5-VL-3B-Instruct"

# 加载模型及预处理器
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

# 读取初始推理结果
with open("results/direct_test_600.jsonl", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

# 加载图像数据
tables = {}
for category in ["random", "popular", "adversarial"]:
    path = f"data/POPE/Full/{category}-00000-of-00001.parquet"
    tables[category] = pq.read_table(path, columns=["image"])

def load_image(sample):
    """根据样本索引读取对应图像。 用法：load_image(sample)。"""
    data = tables[sample["category"]]["image"][
        sample["row_index"]
    ].as_py()
    return Image.open(BytesIO(data["bytes"])).convert("RGB")

def verify(image, question):
    """独立观察图像，生成视觉证据和验证答案。 用法：verify(image, question)。"""
    prompt = (
        f"Question: {question}\n"
        "Carefully inspect the entire image for the object "
        "mentioned in the question. "
        "Consider small and partially visible objects. "
        "Base your decision only on visible evidence.\n"
        "Use the following format:\n"
        "Evidence: a brief description of visual evidence.\n"
        "Answer: yes or no."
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
            max_new_tokens=96,
            do_sample=False
        )

    return processor.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

def parse_answer(response):
    """从视觉证据验证结果中提取最终答案。 用法：parse_answer(response)。"""
    response = response.replace("**", "")
    match = re.search(
        r"answer\s*[:：]\s*(yes|no)\b",
        response.lower()
    )
    return match.group(1) if match else "unknown"

correct = 0
fixed = 0
broken = 0
invalid = 0

# 执行独立视觉证据验证
with open(f"results/verification{suffix}_test_600.jsonl", "w", encoding="utf-8") as f:
    for i, sample in enumerate(samples, 1):
        initial = sample["prediction"]
        if args.negative_only and initial == "yes":
            response, verified, final = "", "skipped", initial
        else:
            image = load_image(sample)
            response = verify(image, sample["question"])
            verified = parse_answer(response)
            final = verified if verified != "unknown" else initial
            invalid += int(verified == "unknown")

        old_correct = initial == sample["answer"]
        new_correct = final == sample["answer"]

        correct += int(new_correct)
        fixed += int(not old_correct and new_correct)
        broken += int(old_correct and not new_correct)

        result = {
            **sample,
            "initial_prediction": initial,
            "verification_response": response,
            "verification_prediction": verified,
            "prediction": final,
            "correct": new_correct
        }

        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()

        print(
            f"[{i}/{len(samples)}] "
            f"初始: {initial} | "
            f"验证后: {final} | "
            f"标准: {sample['answer']}"
        )

print("\n实验完成")
print(f"准确率: {correct / len(samples):.2%}")
print(f"成功纠错数量: {fixed}")
print(f"错误修改数量: {broken}")
print(f"无法解析数量: {invalid}")
