"""Freeze the deployment model for the new capture session (internal review v1.1, comment M6; D-215).

Writes frozen_config.json with SHA-256 hashes of the prototype model (run 0 of nested selection), the code that
scores an image, the environment lock and the core manifest, plus the decision rule, before any new image exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "runs/prototype/20261126-model01/model.json",
    "runs/prototype/20261126-model01/memory_bank.pt",
    "scripts/prototype_core.py",
    "scripts/serve_prototype.py",
    "scripts/run_internal_experiment.py",
    "configs/internal_cv_core_nested.yaml",
    "data/manifests/internal_v2/metadata_core.csv",
    "uv.lock",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/deployment_freeze_20261203/frozen_config.json")
    args = parser.parse_args()
    model = json.loads((ROOT / FILES[0]).read_text(encoding="utf-8"))
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "single scoring run on a new capture session with new specimens (review comment M6)",
        "model_id": model["model_id"],
        "why_run0": "re-uses the prototype model frozen on 26/11 (D-169 rule: fold 0 test images never built a model); "
                    "chosen after the outer-test results of nested selection were known, so it is not a selection "
                    "made blind to test data",
        "input_size": model["input_size"], "aggregation": model["aggregation"], "roi": model["roi"],
        "thresholds": model["thresholds"], "registered_colours": model["registered_colours"],
        "decision_rule": {
            "unregistered_or_unknown_colour": "route to inspector, no automatic verdict",
            "score <= q90": "OK", "q90 < score <= q95": "review", "score > q95": "NG alert",
        },
        "new_session_rules": [
            "labels (OK/NG, sample_id, colour) written and hashed before any scoring",
            "same phone, tele 3x, Pro mode, ISO 100, 1/50 s, WB 5000 K, focus 0.36, stand and ceiling light",
            "every specimen new (never photographed in S04-S09)",
            "scored exactly once with this file; no change of model, threshold, ROI or aggregation afterwards",
            "report counts (TP/FP/FN/TN), number of specimens and coverage; no confidence interval if too few specimens",
        ],
        "files_sha256": {f: sha256(ROOT / f) for f in FILES},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.out, sha256(args.out))


if __name__ == "__main__":
    main()
