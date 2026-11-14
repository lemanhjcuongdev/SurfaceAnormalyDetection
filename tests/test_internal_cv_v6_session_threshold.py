"""Per-session threshold helpers of protocol v6 (D-160); no images, no model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_internal_cv_v6_session_threshold as v6  # noqa: E402


class SessionThresholdTests(unittest.TestCase):
    def test_only_sessions_with_enough_images(self) -> None:
        scores = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 40.0, 50.0])
        sessions = ["S07"] * 5 + ["S08"] * 2
        self.assertEqual(v6.session_thresholds(scores, sessions, 0.95, 5), {"S07": 5.0})

    def test_other_sessions_fall_back_to_the_run_threshold(self) -> None:
        thr = v6.thresholds_for(["S07", "S08", "S06"], {"S07": 5.0}, 50.0)
        self.assertEqual(thr.tolist(), [5.0, 50.0, 50.0])

    def test_leave_one_sample_out_counts_held_out_alerts(self) -> None:
        scores = np.asarray([1.0, 2.0, 3.0, 4.0, 10.0, 11.0])
        samples = ["a", "a", "a", "a", "b", "b"]
        sessions = ["S07"] * 6
        self.assertAlmostEqual(v6.leave_one_sample_out_fpr(scores, samples, sessions, 0.95, 5), 2 / 6)


if __name__ == "__main__":
    unittest.main()
