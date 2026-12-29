import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_internal_cv_v3_efficientad import finished_runs


def test_finished_runs_needs_marker_and_outputs(tmp_path):
    (tmp_path / "run0_done.json").write_text(json.dumps({"run": 0}), encoding="utf-8")
    (tmp_path / "run0_outputs.npz").write_bytes(b"x")
    (tmp_path / "run1_outputs.npz").write_bytes(b"x")      # interrupted before the marker
    (tmp_path / "run3_done.json").write_text("{}", encoding="utf-8")  # marker without outputs
    assert finished_runs(tmp_path, 5) == [0]
