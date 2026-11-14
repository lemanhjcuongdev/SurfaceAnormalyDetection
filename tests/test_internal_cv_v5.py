"""Nested-selection helpers of protocol v5 (D-158); no images, no model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_internal_cv_v5 as v5  # noqa: E402


class AggregateTests(unittest.TestCase):
    def test_max_top_and_percentile(self) -> None:
        grid = np.arange(1.0, 101.0).reshape(10, 10)
        self.assertEqual(v5.aggregate(grid, "max"), 100.0)
        self.assertEqual(v5.aggregate(grid, "top10"), 95.5)
        self.assertAlmostEqual(v5.aggregate(grid, "p99"), 99.01)
        with self.assertRaises(ValueError):
            v5.aggregate(grid, "median")


class CandidateTests(unittest.TestCase):
    def test_order_is_sizes_then_aggregations_then_modes(self) -> None:
        got = v5.candidate_settings(["R256", "R512"], ["max", "p99"], ["run", "colour"])
        self.assertEqual(got[:3], [("R256", "max", "run"), ("R256", "max", "colour"), ("R256", "p99", "run")])
        self.assertEqual(len(got), 8)


class ThresholdTests(unittest.TestCase):
    def test_colour_mode_falls_back_to_the_run_threshold(self) -> None:
        cal = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 40.0, 50.0])
        cal_colours = ["a"] * 5 + ["b"] * 2
        run_thr, per_colour, applied = v5.applied_thresholds(cal, cal_colours, ["a", "b", "c"], "colour", 0.95, 5)
        self.assertEqual(run_thr, 50.0)
        self.assertEqual(per_colour, {"a": 5.0})
        self.assertEqual(applied.tolist(), [5.0, 50.0, 50.0])

    def test_run_mode_ignores_colours(self) -> None:
        cal = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 40.0, 50.0])
        _, per_colour, applied = v5.applied_thresholds(cal, ["a"] * 7, ["a", "b"], "run", 0.95, 5)
        self.assertEqual(per_colour, {})
        self.assertEqual(applied.tolist(), [50.0, 50.0])


class LeaveOneSampleOutTests(unittest.TestCase):
    def test_counts_alerts_of_the_held_out_sample(self) -> None:
        # sample b scores far above a's: when b is held out the threshold comes from a alone and both b images alert
        scores = np.asarray([1.0, 2.0, 3.0, 4.0, 10.0, 11.0])
        samples = ["a", "a", "a", "a", "b", "b"]
        fpr = v5.leave_one_sample_out_fpr(scores, samples, ["x"] * 6, "run", 0.95, 5)
        self.assertAlmostEqual(fpr, 2 / 6)

    def test_single_sample_is_undefined(self) -> None:
        self.assertTrue(np.isnan(v5.leave_one_sample_out_fpr(np.asarray([1.0, 2.0]), ["a", "a"], ["x", "x"], "run", 0.95, 5)))


class SelectionTests(unittest.TestCase):
    def test_recall_then_auroc_then_simplicity(self) -> None:
        rows = [{"order": 0, "inner_recall": 0.5, "inner_auroc": 0.9},
                {"order": 1, "inner_recall": 0.6, "inner_auroc": 0.7},
                {"order": 2, "inner_recall": 0.6, "inner_auroc": 0.8},
                {"order": 3, "inner_recall": 0.6, "inner_auroc": 0.8}]
        self.assertEqual(v5.select_setting(rows)["order"], 2)

    def test_auroc_with_ties(self) -> None:
        self.assertEqual(v5.auroc(np.asarray([0, 0, 1, 1]), np.asarray([1.0, 2.0, 3.0, 4.0])), 1.0)
        self.assertEqual(v5.auroc(np.asarray([0, 1]), np.asarray([2.0, 2.0])), 0.5)


if __name__ == "__main__":
    unittest.main()
