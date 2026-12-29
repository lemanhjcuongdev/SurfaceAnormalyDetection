"""Protocol D-193: S06 split and within-run ranking metric."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_core_results import operating, within_run_auroc  # noqa: E402
from build_core_manifest import split_rows  # noqa: E402


def row(image_id, sample, session, label="OK"):
    return {"image_id": image_id, "sample_id": sample, "capture_session": session, "label": label}


def test_split_keeps_every_row_once():
    rows = [row("a", "M01", "20261009-S04"), row("b", "M16", "20261016-S06"), row("c", "M16", "20261016-S06", "NG"),
            row("d", "M30", "20261030-S09")]
    core, branch = split_rows(rows)
    assert [r["image_id"] for r in core] == ["a", "d"]
    assert [r["image_id"] for r in branch] == ["b", "c"]


def test_split_rejects_a_specimen_on_both_sides():
    with pytest.raises(ValueError):
        split_rows([row("a", "M01", "20261009-S04"), row("b", "M01", "20261016-S06")])


def test_within_run_auroc_ignores_the_scale_of_a_run():
    y = np.array([0, 0, 1, 0, 0, 1])
    run = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    assert within_run_auroc(y, s, run) == 1.0
    moved = s.copy()
    moved[run == 0] += 1000.0
    assert within_run_auroc(y, moved, run) == 1.0


def test_within_run_auroc_weights_runs_by_their_pairs():
    # run 0: one NG against two OK, both ordered (2 of 2); run 1: one NG against one OK, wrong (0 of 1)
    y = np.array([0, 0, 1, 0, 1])
    run = np.array([0, 0, 0, 1, 1])
    s = np.array([1.0, 2.0, 3.0, 5.0, 4.0])
    assert within_run_auroc(y, s, run) == pytest.approx(2 / 3)


def test_within_run_auroc_needs_a_pair():
    with pytest.raises(ValueError):
        within_run_auroc(np.array([0, 1]), np.array([1.0, 2.0]), np.array([0, 1]))


def test_operating_counts_and_gap():
    rows = [{"label": "NG", "alert": "1", "sample_id": "M1"}, {"label": "NG", "alert": "0", "sample_id": "M2"},
            {"label": "OK", "alert": "0", "sample_id": "M3"}, {"label": "OK", "alert": "0", "sample_id": "M4"},
            {"label": "OK", "alert": "1", "sample_id": "M5"}, {"label": "OK", "alert": "0", "sample_id": "M6"}]
    out = operating(rows, "alert")
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (1, 1, 1, 3)
    assert out["recall_minus_fpr"] == pytest.approx(0.25)
    assert out["fnr"] == pytest.approx(0.5)
    assert out["better_than_random_alerts"] is False or not out["better_than_random_alerts"]
