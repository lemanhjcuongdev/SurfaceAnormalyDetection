"""Helper checks for the descriptive diagnostics of D-145/D-146 (no images, no model)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import diagnose_pipeline_bottlenecks as diag  # noqa: E402


class CoverageTests(unittest.TestCase):
    def test_full_cell_square_covers_one_cell(self) -> None:
        mask = np.zeros((256, 256), dtype=bool)
        mask[8:16, 8:16] = True
        stats = diag.coverage_stats(mask)
        self.assertEqual(stats["cells_touched"], 1)
        self.assertAlmostEqual(stats["max_cell_coverage"], 1.0)
        self.assertAlmostEqual(stats["max_window3_coverage"], 1 / 9)
        self.assertAlmostEqual(stats["input_pixels"], 64.0)

    def test_downscaling_keeps_area_and_scales_thickness(self) -> None:
        mask = np.zeros((1024, 1024), dtype=bool)
        mask[:, 100:140] = True  # 40 px wide stripe -> 10 px at 256
        stats = diag.coverage_stats(mask)
        self.assertAlmostEqual(stats["area_fraction"], 40 / 1024)
        self.assertAlmostEqual(stats["thickness_input_px"], stats["thickness_native_px"] / 4)

    def test_empty_mask(self) -> None:
        stats = diag.coverage_stats(np.zeros((64, 64), dtype=bool))
        self.assertEqual(stats["cells_touched"], 0)
        self.assertEqual(stats["thickness_native_px"], 0.0)


class StatisticsTests(unittest.TestCase):
    def test_icc_is_one_without_within_group_spread(self) -> None:
        values = np.asarray([1.0, 1.0, 5.0, 5.0, 9.0, 9.0])
        groups = np.asarray(["a", "a", "b", "b", "c", "c"])
        self.assertAlmostEqual(diag.icc_oneway(values, groups)["icc1"], 1.0)

    def test_icc_is_low_when_groups_share_the_same_mean(self) -> None:
        values = np.asarray([1.0, 5.0, 1.0, 5.0, 1.0, 5.0])
        groups = np.asarray(["a", "a", "b", "b", "c", "c"])
        self.assertLess(diag.icc_oneway(values, groups)["icc1"], 0.0)

    def test_hanley_mcneil_shrinks_with_more_positives(self) -> None:
        self.assertGreater(diag.hanley_mcneil_se(0.95, 13, 86), diag.hanley_mcneil_se(0.95, 52, 86))


if __name__ == "__main__":
    unittest.main()
