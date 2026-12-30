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

# 加载模型
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model.eval()

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    use_fast=False,
    max_pixels=512 * 28 * 28
)

# 读取第一次视觉验证结果
with open(f"results/verification{suffix}_test_600.jsonl", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

# 加载图像数据
tables = {}
for category in ["random", "popular", "adversarial"]:
    path = f"data/POPE/Full/{category}-00000-of-00001.parquet"
    tables[category] = pq.read_table(path, columns=["image"])

def load_image(sample):
    """读取样本对应的原始图像。 用法：load_image(sample)。"""
    data = tables[sample["category"]]["image"][
        sample["row_index"]
    ].as_py()
    return Image.open(BytesIO(data["bytes"])).convert("RGB")

def make_views(image):
    """生成原始图像和四个相互重叠的局部放大图。 用法：make_views(image)。"""
    w, h = image.size
    cw, ch = int(w * 0.6), int(h * 0.6)
    views = [image]

    for x, y in [(0, 0), (w-cw, 0), (0, h-ch), (w-cw, h-ch)]:
        crop = image.crop((x, y, x+cw, y+ch))
        views.append(
            crop.resize((w, h), Image.Resampling.BICUBIC)
        )

    return views

def local_verify(image, question):
    """利用全局图像与局部放大图再次验证目标物体。 用法：local_verify(image, question)。"""
    views = make_views(image)

    prompt = (
        f"Question: {question}\n"
        "The first image is the full image. "
        "The following four images show enlarged regions "
        "of the same image. "
        "Look carefully for the requested object in all views. "
        "A partially visible object counts if it is recognizable. "
        "Do not confuse similar objects with the requested object. "
        "Answer only yes or no."
    )

    content = [{"type": "image"} for _ in views]
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=views,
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
    """解析模型输出的yes、no或uncertain。 用法：parse_answer(response)。"""
    response = response.lower().replace("**", "").strip()
    match = re.match(r"(?:answer\s*[:：]\s*)?(yes|no|uncertain)\b", response)
    return match.group(1) if match else "unknown"

correct = 0
fixed = 0
broken = 0
triggered = 0

# 实施条件式自纠错
with open(f"results/ours{suffix}_test_600.jsonl", "w", encoding="utf-8") as f:
    for i, sample in enumerate(samples, 1):
        initial = sample["initial_prediction"]
        verified = sample["verification_prediction"]

        final = initial
        local_answer = "not_triggered"
        local_response = ""

        # 仅在两次答案不一致时进行局部验证
        if verified in ["yes", "no"] and initial != verified:
            triggered += 1

            image = load_image(sample)
            local_response = local_verify(image, sample["question"])
            local_answer = parse_answer(local_response)

            # 两次验证一致才允许修改初始答案
            if local_answer == verified:
                final = verified

        old_correct = initial == sample["answer"]
        new_correct = final == sample["answer"]

        correct += int(new_correct)
        fixed += int(not old_correct and new_correct)
        broken += int(old_correct and not new_correct)

        result = {
            **sample,
            "local_response": local_response,
            "local_prediction": local_answer,
            "prediction": final,
            "correct": new_correct
        }

        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()

        print(
            f"[{i}/{len(samples)}] "
            f"初始:{initial} | 验证:{verified} | "
            f"局部:{local_answer} | 最终:{final} | "
            f"标准:{sample['answer']}"
        )

print("\n实验完成")
print(f"准确率: {correct / len(samples):.2%}")
print(f"触发局部验证数量: {triggered}")
print(f"成功纠错数量: {fixed}")
print(f"错误修改数量: {broken}")
