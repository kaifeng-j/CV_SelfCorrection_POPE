import json
import random
from pathlib import Path
import pyarrow.parquet as pq

# 固定随机种子，保证实验可复现
rng = random.Random(42)

categories = ["random", "popular", "adversarial"]
records = {}

# 读取题目、标准答案和图像来源
for category in categories:
    path = f"data/POPE/Full/{category}-00000-of-00001.parquet"

    rows = pq.read_table(
        path,
        columns=["question", "answer", "image_source"]
    ).to_pylist()

    for index, row in enumerate(rows):
        row["category"] = category
        row["row_index"] = index

    records[category] = rows

# 按图像划分调试集和正式实验集
images = sorted({
    row["image_source"]
    for rows in records.values()
    for row in rows
})

rng.shuffle(images)
dev_images = set(images[:len(images) // 10])

dev_samples = []
test_samples = []

# 每个类别分别抽取数量均衡的正负样本
for category in categories:
    for label in ["yes", "no"]:
        candidates = [
            row for row in records[category]
            if row["answer"] == label
        ]

        dev_pool = [
            row for row in candidates
            if row["image_source"] in dev_images
        ]

        test_pool = [
            row for row in candidates
            if row["image_source"] not in dev_images
        ]

        dev_samples.extend(rng.sample(dev_pool, 5))
        test_samples.extend(rng.sample(test_pool, 100))

# 检查调试集与正式实验集是否存在图像重叠
assert not (
    {r["image_source"] for r in dev_samples}
    & {r["image_source"] for r in test_samples}
)

# 保存样本清单
def save_jsonl(samples, filename):
    """将样本列表保存为JSONL文件，每行对应一条样本。 用法：save_jsonl(samples, filename)。"""
    with open(filename, "w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

Path("data/samples").mkdir(parents=True, exist_ok=True)

save_jsonl(dev_samples, "data/samples/dev_30.jsonl")
save_jsonl(test_samples, "data/samples/test_600.jsonl")

print("调试样本数量:", len(dev_samples))
print("正式实验样本数量:", len(test_samples))
print("样本划分完成")
