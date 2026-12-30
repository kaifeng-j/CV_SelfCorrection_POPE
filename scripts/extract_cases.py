import json
import csv
import pyarrow.parquet as pq
from pathlib import Path
from io import BytesIO
from PIL import Image

# 读取完整算法实验结果
with open("results/ours_test_600.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

# 对案例进行分类
groups = {
    "successful_correction": [],
    "prevented_error": [],
    "missed_correction": [],
    "introduced_error": []
}

for row in rows:
    initial = row["initial_prediction"]
    verified = row["verification_prediction"]
    final = row["prediction"]
    label = row["answer"]

    if initial != label and final == label:
        groups["successful_correction"].append(row)

    elif initial == label and verified in ("yes", "no") and verified != label and final == label:
        groups["prevented_error"].append(row)

    elif initial != label and verified == label and final != label:
        groups["missed_correction"].append(row)

    elif initial == label and final != label:
        groups["introduced_error"].append(row)

# 加载原始图像
tables = {}
for category in ["random", "popular", "adversarial"]:
    path = f"data/POPE/Full/{category}-00000-of-00001.parquet"
    tables[category] = pq.read_table(path, columns=["image"])

Path("results/cases").mkdir(parents=True, exist_ok=True)

case_records = []

# 每种类型按固定顺序提取前两个案例
for group, samples in groups.items():
    print(group, "案例总数:", len(samples))

    for i, row in enumerate(samples[:2], 1):
        data = tables[row["category"]]["image"][
            row["row_index"]
        ].as_py()

        image = Image.open(BytesIO(data["bytes"])).convert("RGB")
        filename = f"{group}_{i}.png"
        image.save(f"results/cases/{filename}")

        case_records.append({
            "case_type": group,
            "image": filename,
            "category": row["category"],
            "question": row["question"],
            "answer": row["answer"],
            "initial": row["initial_prediction"],
            "verification": row["verification_prediction"],
            "local": row["local_prediction"],
            "final": row["prediction"],
            "evidence": row["verification_response"]
        })

# 保存案例分析记录
if case_records:
    with open("results/cases/cases.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=case_records[0].keys())
        writer.writeheader()
        writer.writerows(case_records)

print("案例提取完成")
