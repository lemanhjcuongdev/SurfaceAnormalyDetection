"""Fold assignment, development selection and nested thresholds for protocol D-143 (no model, no images)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_dev_cv_calibration as cv  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "configs" / "internal_dev_cv_v3.yaml").read_text(encoding="utf-8"))


def meta(image_id: str, session: str, label: str, sample: str = "M01") -> dict[str, str]:
    return {"image_id": image_id, "capture_session": session, "label": label, "sample_id": sample}


class FoldAssignmentTests(unittest.TestCase):
    def test_every_sample_gets_one_fold_and_ok_is_balanced(self) -> None:
        ok = {"A": 10, "B": 4, "C": 4, "D": 3, "E": 2, "F": 1}
        ng = {"C": 2, "G": 3}
        folds = cv.assign_folds(ok, ng, 3)
        self.assertEqual(set(folds), set(ok) | set(ng))
        totals = [sum(ok.get(s, 0) for s, f in folds.items() if f == i) for i in range(3)]
        self.assertEqual(sorted(totals), [7, 7, 10])

    def test_assignment_is_deterministic_and_order_free(self) -> None:
        ok = {"M02": 2, "M01": 2, "M03": 5}
        first = cv.assign_folds(ok, {"M04": 1}, 2)
        second = cv.assign_folds(dict(reversed(list(ok.items()))), {"M04": 1}, 2)
        self.assertEqual(first, second)
        self.assertEqual(first["M03"], 0)

    def test_ng_only_samples_go_to_folds_with_fewest_ng(self) -> None:
        folds = cv.assign_folds({"A": 2, "B": 2}, {"A": 3, "X": 1}, 2)
        self.assertNotEqual(folds["X"], folds["A"])


class DevelopmentSelectionTests(unittest.TestCase):
    def test_test_sessions_are_skipped_and_labels_checked(self) -> None:
        metadata = {
            "a": meta("a", "20261009-S04", "OK"), "b": meta("b", "20261023-S07", "OK"),
            "c": meta("c", "20261016-S06", "NG"), "t1": meta("t1", "20261029-S08", "NG"),
            "t2": meta("t2", "20261030-S09", "OK"),
        }
        split_of = {"a": "model", "b": "calibration", "c": "excluded", "t1": "test", "t2": "test"}
        ok_ids, ng_ids = cv.select_development(metadata, split_of, CONFIG)
        self.assertEqual((ok_ids, ng_ids), (["a", "b"], ["c"]))

    def test_mislabelled_development_image_is_refused(self) -> None:
        metadata = {"a": meta("a", "20261009-S04", "NG")}
        with self.assertRaises(ValueError):
            cv.select_development(metadata, {"a": "model"}, CONFIG)

    def test_unknown_session_is_refused(self) -> None:
        metadata = {"a": meta("a", "20261101-S10", "OK")}
        with self.assertRaises(ValueError):
            cv.select_development(metadata, {"a": "model"}, CONFIG)


class ThresholdTests(unittest.TestCase):
    def test_nested_thresholds_never_use_their_own_fold(self) -> None:
        scores = np.asarray([1.0, 2.0, 3.0, 100.0, 5.0, 6.0])
        folds = np.asarray([0, 0, 0, 1, 2, 2])
        thresholds = cv.nested_fold_thresholds(scores, folds, 3, 0.95)
        self.assertEqual(thresholds[1], 6.0)      # fold 1 holds the outlier, so its threshold ignores it
        self.assertEqual(thresholds[0], 100.0)

    def test_operating_counts(self) -> None:
        labels = np.asarray([0, 0, 1, 1, 1], dtype=np.uint8)
        alerts = np.asarray([1, 0, 1, 1, 0], dtype=np.uint8)
        counts = cv.operating_counts(labels, alerts)
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"], counts["tn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(counts["recall"], 2 / 3)
        self.assertAlmostEqual(counts["fpr"], 0.5)

    def test_d_score_is_max_of_smoothed_map(self) -> None:
        maps = np.zeros((1, 4, 4), dtype=np.float32)
        maps[0, 1, 1] = 16.0
        self.assertAlmostEqual(float(cv.d_scores(maps)[0]), 4.0)


if __name__ == "__main__":
    unittest.main()
