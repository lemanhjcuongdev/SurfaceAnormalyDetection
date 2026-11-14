"""Image score and per-colour thresholds of protocol v4 (D-156); no images, no model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_internal_cv_v4 as v4  # noqa: E402


class PercentileScoreTests(unittest.TestCase):
    def test_p100_is_the_maximum_and_p99_is_below_it(self) -> None:
        grid = np.arange(2688, dtype=np.float32).reshape(42, 64)
        self.assertEqual(v4.percentile_score(grid, 100), 2687.0)
        self.assertAlmostEqual(v4.percentile_score(grid, 99), 2660.13, places=2)

    def test_one_hot_cell_does_not_move_the_percentile(self) -> None:
        grid = np.full((42, 64), 10.0, dtype=np.float32)
        grid[3, 5] = 1000.0
        self.assertEqual(v4.percentile_score(grid, 99), 10.0)


class ColourThresholdTests(unittest.TestCase):
    def test_only_colours_with_enough_images_get_a_threshold(self) -> None:
        scores = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 8.0])
        colours = ["a", "a", "a", "a", "a", "b", "b"]
        self.assertEqual(v4.colour_thresholds(scores, colours, 0.95, 5), {"a": 5.0})

    def test_nearest_rank_matches_the_run_rule(self) -> None:
        scores = np.arange(1.0, 21.0)
        colours = ["a"] * 20
        self.assertEqual(v4.colour_thresholds(scores, colours, 0.95, 5), {"a": 19.0})

    def test_fallback_to_the_run_threshold(self) -> None:
        self.assertEqual(v4.threshold_for("b", {"a": 5.0}, 7.5), 7.5)
        self.assertEqual(v4.threshold_for("a", {"a": 5.0}, 7.5), 5.0)


if __name__ == "__main__":
    unittest.main()
