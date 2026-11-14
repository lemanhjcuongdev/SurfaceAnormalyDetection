"""Colour folds, run roles and operating counts for protocol D-151 (no model, no images)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_internal_cv_v3 as cv  # noqa: E402


class ColourTests(unittest.TestCase):
    def test_primary_colour_is_most_frequent_then_alphabetical(self) -> None:
        got = cv.primary_colours({"M1": ["xanh", "bac", "bac"], "M2": ["xanh", "bac"]})
        self.assertEqual(got, {"M1": "bac", "M2": "bac"})

    def test_same_colour_samples_spread_over_folds(self) -> None:
        samples = {f"S{n}": ("bac", 3, 0) for n in range(5)}
        samples.update({f"X{n}": ("xanh", 2, 1) for n in range(3)})
        folds = cv.assign_colour_folds(samples, 5)
        self.assertEqual(sorted(folds[f"S{n}"] for n in range(5)), [0, 1, 2, 3, 4])
        self.assertEqual(len({folds[f"X{n}"] for n in range(3)}), 3)

    def test_assignment_is_deterministic(self) -> None:
        samples = {"M1": ("bac", 3, 2), "M2": ("bac", 1, 0), "M3": ("do", 4, 0), "M4": ("bac", 2, 1)}
        reordered = dict(reversed(list(samples.items())))
        self.assertEqual(cv.assign_colour_folds(samples, 3), cv.assign_colour_folds(reordered, 3))

    def test_ng_heavy_samples_are_balanced(self) -> None:
        samples = {"A": ("bac", 1, 10), "B": ("bac", 1, 9), "C": ("bac", 1, 1), "D": ("bac", 1, 1)}
        folds = cv.assign_colour_folds(samples, 2)
        self.assertNotEqual(folds["A"], folds["B"])


class RoleTests(unittest.TestCase):
    def test_every_fold_is_tested_once_and_roles_never_overlap(self) -> None:
        tested, calibrated = [], []
        for r in range(5):
            test, cal, model = cv.run_roles(r, 5)
            self.assertNotIn(test, model)
            self.assertNotIn(cal, model)
            self.assertNotEqual(test, cal)
            self.assertEqual(len(model), 3)
            tested.append(test)
            calibrated.append(cal)
        self.assertEqual(sorted(tested), list(range(5)))
        self.assertEqual(sorted(calibrated), list(range(5)))

    def test_operating_counts(self) -> None:
        out = cv.operating(np.asarray([0, 0, 1, 1]), np.asarray([1, 0, 1, 0]))
        self.assertEqual((out["tp"], out["fp"], out["fn"], out["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(out["recall"], 0.5)
        self.assertAlmostEqual(out["fpr"], 0.5)


if __name__ == "__main__":
    unittest.main()
