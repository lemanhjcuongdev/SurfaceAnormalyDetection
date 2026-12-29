"""Selection rules of the v5 manuscript figures (D-167); no images, no model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import render_cv_v5_figures as fig  # noqa: E402


class MedianPickTests(unittest.TestCase):
    def test_odd_count_takes_the_middle(self) -> None:
        self.assertEqual(fig.median_pick([(3.0, "c"), (1.0, "a"), (2.0, "b")]), "b")

    def test_even_count_takes_the_lower_median(self) -> None:
        self.assertEqual(fig.median_pick([(4.0, "d"), (1.0, "a"), (3.0, "c"), (2.0, "b")]), "b")

    def test_ties_break_by_id(self) -> None:
        self.assertEqual(fig.median_pick([(1.0, "b"), (1.0, "a"), (1.0, "c")]), "b")

    def test_groups_are_independent(self) -> None:
        picks = fig.median_by_group([("x", 1.0, "a"), ("x", 2.0, "b"), ("x", 3.0, "c"), ("y", 5.0, "d")])
        self.assertEqual(picks, {"x": "b", "y": "d"})


class FailureCaseTests(unittest.TestCase):
    def test_low_near_and_fp_are_disjoint_and_ordered(self) -> None:
        def rec(i, label, alert, score, threshold=10.0):
            return {"image_id": i, "label": label, "alert": alert, "score": score, "threshold": threshold}

        records = [
            rec("n1", "NG", 0, 2.0),   # ratio 0.2 -> lowest
            rec("n2", "NG", 0, 4.0),   # ratio 0.4 -> second lowest
            rec("n3", "NG", 0, 9.0),   # ratio 0.9 -> nearest 1
            rec("n4", "NG", 0, 8.0),   # ratio 0.8 -> second nearest
            rec("n5", "NG", 1, 20.0),  # detected: never selected
            rec("o1", "OK", 1, 15.0),  # ratio 1.5
            rec("o2", "OK", 1, 18.0),  # ratio 1.8 -> first FP
            rec("o3", "OK", 0, 3.0),   # no alert: never selected
        ]
        cases = fig.select_failure_cases(records)
        self.assertEqual([i for _, i in cases], ["n1", "n2", "n3", "n4", "o2", "o1"])
        self.assertEqual([r for r, _ in cases[:2]], ["NG bỏ sót, điểm thấp nhất so với ngưỡng"] * 2)
        self.assertEqual(cases[4][0], "OK cảnh báo giả, tỷ số điểm trên ngưỡng cao nhất")


if __name__ == "__main__":
    unittest.main()
