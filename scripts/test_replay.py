"""用法：python scripts/test_replay.py。运行决策边界和历史结果校验，无需显卡。"""
import csv
import unittest
from replay import BASE, decide, prepare, score


class DecisionTests(unittest.TestCase):
    """测试两种复核规则，执行本文件即可运行所有测试。"""

    def test_agreement(self):
        """用途：两次验证同意才改答。用法：由 unittest 自动运行。"""
        self.assertEqual(decide("no", "yes", "yes"), ("yes", 1, 1))
        self.assertEqual(decide("no", "yes", "no"), ("no", 1, 1))
        self.assertEqual(decide("no", "yes", "unknown"), ("no", 1, 1))

    def test_fallback(self):
        """用途：全图输出无效或相同时回退。用法：由 unittest 自动运行。"""
        self.assertEqual(decide("no", "unknown", "not_triggered"), ("no", 1, 0))
        self.assertEqual(decide("yes", "yes", "not_triggered"), ("yes", 1, 0))
        with self.assertRaises(ValueError):
            decide("yes", "no", "not_triggered")

    def test_asymmetry(self):
        """用途：验证单向复核无法纠正初始误报。用法：由 unittest 自动运行。"""
        self.assertEqual(decide("yes", "no", "no"), ("no", 1, 1))
        self.assertEqual(decide("yes", "no", "no", True), ("yes", 0, 0))

    def test_records(self):
        """用途：核对本次实验的历史记录。用法：由 unittest 自动运行。"""
        with (BASE / "reported/votes.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        prepare(rows)
        test = [r for r in rows if r["split"] == "test"]
        self.assertEqual(len({r["pair"] for r in test}), 571)
        full, lite = [score(test, method, "test") for method in ("ours", "negative_only")]
        self.assertEqual((full["fixed"], full["broken"]), (9, 4))
        self.assertEqual((full["calls"], lite["calls"]), (1314, 1079))
        self.assertTrue(all(r["ours"] == r["negative_only"] for r in test))


if __name__ == "__main__":
    unittest.main()
