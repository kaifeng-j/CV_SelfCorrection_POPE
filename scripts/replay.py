"""仅用标准库核对原始输出或重放脱敏预测。用法见 README。"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
METHODS = ("direct", "critique", "verification", "ours", "negative_only")
VALID = {"yes", "no"}


def decide(first, evidence, local, negative_only=False):
    """根据三个判断返回最终值、全图验证次数和多图复核次数。用法：decide('no','yes','yes')。"""
    if negative_only and first == "yes":
        return first, 0, 0
    trigger = evidence in VALID and evidence != first
    if trigger and local == "not_triggered":
        raise ValueError("缺少已触发的多图判断，不能离线模拟这条路径")
    return (evidence if trigger and local == evidence else first), 1, int(trigger)


def load_map(path, total):
    """按类别和行号建立索引并拒绝重复记录。用法：load_map(path, 600)。"""
    with path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_id = {(r["category"], r["row_index"]): r for r in rows}
    if len(rows) != total or len(by_id) != total:
        raise ValueError(f"{path} 条数有误或键重复")
    return by_id


def collect(results, samples):
    """核对四组原始结果，移除问题与自由文本。用法：collect(results, samples)。"""
    images, pairs, output, seen = {}, {}, [], set()
    for split, total in (("dev", 30), ("test", 600)):
        tag = f"{split}_{total}.jsonl"
        src = load_map(samples / tag, total)
        runs = [load_map(results / f"{method}_{tag}", total) for method in METHODS[:4]]
        if any(group.keys() != src.keys() for group in runs):
            raise ValueError("方法间样本索引不同")
        current = {r["image_source"] for r in src.values()}
        if current & seen:
            raise ValueError("两个集合中出现相同图像")
        seen.update(current)
        for key, item in src.items():
            rows = [group[key] for group in runs]
            d, c, v, o = rows
            for r in rows:
                if any(r[k] != item[k] for k in ("image_source", "question", "answer")):
                    raise ValueError(f"{key} 图文或标签不一致")
                if r["correct"] != (r["prediction"] == r["answer"]):
                    raise ValueError(f"{key} 正确性字段有误")
            if any(r["initial_prediction"] != d["prediction"] for r in rows[1:]):
                raise ValueError("初答不一致")
            if any(o[k] != v[k] for k in ("verification_prediction", "verification_response")):
                raise ValueError("两种方法的全图证据不一致")
            image = images.setdefault(item["image_source"], len(images) + 1)
            pair = pairs.setdefault((image, item["question"]), len(pairs) + 1)
            output.append(dict(split=split, category=key[0], row=key[1], image=image,
                               pair=pair, label=item["answer"], direct=d["prediction"],
                               critique=c["prediction"], evidence=v["verification_prediction"],
                               verification=v["prediction"], local=o["local_prediction"],
                               ours=o["prediction"]))
    return output


def write_csv(path, rows):
    """按首行字段名写出 CSV。用法：write_csv(path, rows)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare(rows):
    """校验投票表并计算事后单向验证策略。用法：prepare(rows)，对记录原地补列。"""
    for split, count in (("dev", 5), ("test", 100)):
        subset = [r for r in rows if r["split"] == split]
        expected = {(k, y): count for k in ("random", "popular", "adversarial") for y in VALID}
        if Counter((r["category"], r["label"]) for r in subset) != expected:
            raise ValueError(f"{split} 分层数目有误")
        if len({(r["category"], r["row"]) for r in subset}) != len(subset):
            raise ValueError("存在重复数据行")
    if len(rows) != 630 or ({r["image"] for r in rows if r["split"] == "dev"} &
                            {r["image"] for r in rows if r["split"] == "test"}):
        raise ValueError("数据划分不符合实验记录")
    for r in rows:
        if any(r[m] not in VALID for m in METHODS[:4]):
            raise ValueError("存在无效最终预测，请先单独诊断")
        d, v, l = r["direct"], r["evidence"], r["local"]
        if r["verification"] != (v if v in VALID else d):
            raise ValueError("全图验证解析回退异常")
        pred, _, t = decide(d, v, l)
        if pred != r["ours"] or t != int(l != "not_triggered"):
            raise ValueError("重放不符合原始复核记录")
        r["negative_only"], r["verify_n"], r["local_n"] = decide(d, v, l, True)
        r["trigger"] = t


def score(rows, method, group):
    """统计混淆矩阵和相对初答的纠错行为。用法：score(rows, 'ours', 'test')。"""
    n = len(rows)
    counts = Counter((r["label"], r[method]) for r in rows)
    tp, tn = counts["yes", "yes"], counts["no", "no"]
    fp, fn = counts["no", "yes"], counts["yes", "no"]
    fixed = sum(r["direct"] != r["label"] == r[method] for r in rows)
    broken = sum(r["direct"] == r["label"] != r[method] for r in rows)
    calls = dict(direct=n, critique=2*n, verification=2*n,
                 ours=2*n + sum(r["trigger"] for r in rows),
                 negative_only=n + sum(r["verify_n"] + r["local_n"] for r in rows))
    return dict(group=group, method=method, n=n, tp=tp, fp=fp, tn=tn, fn=fn,
                accuracy=round(100*(tp+tn)/n, 4), precision=round(100*tp/(tp+fp), 4),
                recall=round(100*tp/(tp+fn), 4), f1=round(200*tp/(2*tp+fp+fn), 4),
                fpr=round(100*fp/(fp+tn), 4), fixed=fixed, broken=broken, calls=calls[method])


def cluster_interval(rows, repeats=10000, seed=42):
    """按图像成簇有放回抽样，求配对准确率差的百分位区间。用法：cluster_interval(rows)。"""
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["image"]].append(int(r["ours"] == r["label"]) - int(r["direct"] == r["label"]))
    groups = [(sum(v), len(v)) for v in blocks.values()]
    rng = random.Random(seed)
    changes = []
    for _ in range(repeats):
        draw = rng.choices(groups, k=len(groups))
        changes.append(100 * sum(g[0] for g in draw) / sum(g[1] for g in draw))
    changes.sort()
    return [round(changes[int(p * (repeats-1))], 4) for p in (0.025, 0.975)]


def main():
    """解析命令行并生成报告。用法：python scripts/replay.py，可选 --raw 和 --samples。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="四组调试和测试结果所在目录")
    parser.add_argument("--samples", type=Path, default=BASE / "data/samples")
    parser.add_argument("--out", type=Path, default=BASE / "results/replay")
    args = parser.parse_args()
    if args.raw:
        rows = collect(args.raw, args.samples)
        write_csv(args.out / "votes.csv", rows)
    else:
        with (BASE / "reported/votes.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    prepare(rows)
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    unique = {}
    for r in test:
        first = unique.setdefault(r["pair"], r)
        if any(first[k] != r[k] for k in ("image", "label", *METHODS)):
            raise ValueError("重复图文对的标签或预测不一致，请人工核对")
    groups = {"dev": dev, "test": test, "unique": list(unique.values())}
    for cat in ("random", "popular", "adversarial"):
        groups[cat] = [r for r in test if r["category"] == cat]
    stats = [score(subset, method, group) for group, subset in groups.items() for method in METHODS]
    write_csv(args.out / "summary.csv", stats)
    conflicts = [r for r in test if r["trigger"]]
    write_csv(args.out / "conflicts.csv", conflicts)
    details = dict(dev_images=len({r["image"] for r in dev}), test_images=len({r["image"] for r in test}),
                   unique_pairs=len(unique), invalid_evidence=sum(r["evidence"] not in VALID for r in test),
                   conflicts=len(conflicts), no_to_yes=sum(r["direct"] == "no" for r in conflicts),
                   decisions=dict(Counter(("accept" if r["ours"] != r["direct"] else "reject")
                                          + "_" + r["label"] for r in conflicts)),
                   changed_images=len({r["image"] for r in test if r["direct"] != r["ours"]}),
                   different_predictions=sum(r["ours"] != r["negative_only"] for r in test),
                   accuracy_difference_pp_95=cluster_interval(test), seed=42, repeats=10000)
    result = json.dumps(details, ensure_ascii=False, indent=2)
    (args.out / "audit.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    for s in stats:
        if s["group"] in ("test", "unique"):
            print(s)


if __name__ == "__main__":
    main()

