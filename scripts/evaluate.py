import json
import csv

methods = ["direct", "critique", "verification", "ours"]
results = {}

def load_results(method):
    """读取实验结果，并使用类别和样本索引建立映射。 用法：load_results(method)。"""
    path = f"results/{method}_test_600.jsonl"
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    mapping = {
        (r["category"], r["row_index"]): r
        for r in rows
    }
    assert len(rows) == len(mapping) == 600
    return mapping

# 加载并检查四组实验结果
for method in methods:
    results[method] = load_results(method)

baseline = results["direct"]

for method in methods:
    assert results[method].keys() == baseline.keys()
    assert all(
        r["answer"] == baseline[k]["answer"]
        for k, r in results[method].items()
    )

def ratio(a, b):
    """计算百分比，避免除零错误。 用法：ratio(a, b)。"""
    return round(a / b * 100, 2) if b else 0

def evaluate(method, category):
    """计算指定方法在指定数据类别下的评价指标。 用法：evaluate(method, category)。"""
    rows = [
        (key, row)
        for key, row in results[method].items()
        if category == "all" or row["category"] == category
    ]

    n = len(rows)
    tp = fp = tn = fn = correct = 0
    fixed = broken = invalid = 0
    base_right = base_wrong = 0
    positives = negatives = 0

    for key, row in rows:
        label = row["answer"]
        pred = row["prediction"]
        initial = baseline[key]["prediction"]

        positives += int(label == "yes")
        negatives += int(label == "no")

        tp += int(label == "yes" and pred == "yes")
        fp += int(label == "no" and pred == "yes")
        tn += int(label == "no" and pred == "no")
        fn += int(label == "yes" and pred == "no")
        invalid += int(pred not in ["yes", "no"])

        correct += int(pred == label)
        base_right += int(initial == label)
        base_wrong += int(initial != label)

        fixed += int(initial != label and pred == label)
        broken += int(initial == label and pred != label)

    return {
        "method": method,
        "category": category,
        "samples": n,
        "accuracy": ratio(correct, n),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, positives),
        "f1": ratio(2 * tp, positives + tp + fp),
        "false_positive_rate": ratio(fp, negatives),
        "correction_rate": ratio(fixed, base_wrong),
        "mis_correction_rate": ratio(broken, base_right),
        "fixed": fixed,
        "broken": broken,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "invalid": invalid
    }

# 分别计算整体指标和三个类别的指标
summary = []

for category in ["all", "random", "popular", "adversarial"]:
    print("\nCategory:", category)

    for method in methods:
        row = evaluate(method, category)
        summary.append(row)

        print(
            f"{method:14s} "
            f"Acc={row['accuracy']:.2f}% "
            f"F1={row['f1']:.2f}% "
            f"FPR={row['false_positive_rate']:.2f}%"
        )

# 保存完整统计结果
with open("results/metrics_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\n评价完成，结果已保存至 results/metrics_summary.csv")
