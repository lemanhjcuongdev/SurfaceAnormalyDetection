"""Coreset search and fixed-FPR counting used by the exploratory variants of D-154 (no images)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import explore_cv_v3_variants as ex  # noqa: E402


class CoresetTests(unittest.TestCase):
    def test_greedy_picks_the_farthest_points_first(self) -> None:
        features = torch.tensor([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [0.0, 5.0], [10.0, 5.0]])
        self.assertEqual(ex.greedy_coreset(features, 3, first=0), [0, 4, 2])

    def test_fast_and_reference_formulas_agree(self) -> None:
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(400, 16, generator=generator)
        self.assertEqual(ex.greedy_coreset(features, 40, first=7), ex.greedy_coreset(features, 40, first=7, fast=True))

    def test_selected_points_are_unique(self) -> None:
        features = torch.randn(200, 8, generator=torch.Generator().manual_seed(1))
        chosen = ex.greedy_coreset(features, 50, first=3)
        self.assertEqual(len(set(chosen)), 50)


class FixedFprTests(unittest.TestCase):
    def test_zero_allowance_uses_the_highest_ok_score(self) -> None:
        ok, ng = np.arange(10.0), np.asarray([8.5, 9.5, 12.0])
        self.assertEqual(ex.recall_at_fpr(ok, ng, 0.05), (2, 0))

    def test_allowance_counts_ok_above_the_threshold(self) -> None:
        ok, ng = np.arange(20.0), np.asarray([17.5, 18.5, 3.0])
        self.assertEqual(ex.recall_at_fpr(ok, ng, 0.10), (2, 2))


if __name__ == "__main__":
    unittest.main()
