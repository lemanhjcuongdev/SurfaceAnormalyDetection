"""Follow-up of check 3 of `audit_data_leakage.py` (D-185): are the near-identical thumbnail pairs the same
physical frame, or only plain surfaces that look alike when shrunk?

For every flagged pair, and for reference pairs (consecutive frames of one sample; random pairs of different
samples with the same colour and session), this computes the normalised cross-correlation of the
high-frequency content (image minus its Gaussian blur) at 512 px on the long side. A frame shot twice in the
same placement (burst, re-saved copy) keeps its fine texture and correlates strongly; two different pieces,
or one piece placed again, do not. Images are read programmatically only; nothing is displayed.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def highpass(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img.shape[0] < img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    img = cv2.resize(img, (384, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = img - cv2.GaussianBlur(img, (0, 0), 3)
    hp -= hp.mean()
    return hp / (np.linalg.norm(hp) + 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/manifests/internal_v2/metadata.csv")
    parser.add_argument("--v3-run", type=Path, default=ROOT / "runs/internal_cv_v3/20261113-run01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = {m["image_id"]: m for m in read(args.metadata)}
    per = {r["image_id"]: r for r in read(args.v3_run / "per_image.csv")}
    fold = {r["sample_id"]: int(r["fold"]) for r in read(args.v3_run / "folds.csv")}
    cache: dict[str, np.ndarray] = {}

    def ncc(a: str, b: str) -> float:
        for i in (a, b):
            if i not in cache:
                cache[i] = highpass(Path(meta[i]["image_path"]))
        return float((cache[a] * cache[b]).sum())

    flagged = read(args.audit_dir / "near_identical_pairs.csv")
    rows = []
    for p in flagged:
        a, b = p["image_a"], p["image_b"]
        sa, sb = meta[a]["sample_id"], meta[b]["sample_id"]
        rows.append({**p, "session_a": per[a]["session"], "session_b": per[b]["session"],
                     "colour_a": per[a]["colour"], "colour_b": per[b]["colour"],
                     "fold_a": fold[sa], "fold_b": fold[sb], "cross_fold": fold[sa] != fold[sb],
                     "hp_ncc": round(ncc(a, b), 4)})
    # reference 1: consecutive frames of the same sample (same placement is likely)
    by_sample: dict[str, list[str]] = {}
    for i, m in sorted(meta.items(), key=lambda kv: Path(kv[1]["image_path"]).name):
        by_sample.setdefault(m["sample_id"], []).append(i)
    same = [ncc(v[j], v[j + 1]) for v in by_sample.values() for j in range(len(v) - 1)]
    # reference 2: different samples, same colour and session
    rng = random.Random(args.seed)
    groups: dict[tuple[str, str], list[str]] = {}
    for i in meta:
        groups.setdefault((per[i]["session"], per[i]["colour"]), []).append(i)
    pairs = [(a, b) for g in groups.values() for a in g for b in g if a < b and meta[a]["sample_id"] != meta[b]["sample_id"]]
    rng.shuffle(pairs)
    diff = [ncc(a, b) for a, b in pairs[:300]]
    with (args.audit_dir / "near_identical_followup.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    q = lambda xs, p: round(float(np.percentile(xs, p)), 4)  # noqa: E731
    summary = {
        "flagged_pairs": len(rows),
        "flagged_cross_fold": sum(r["cross_fold"] for r in rows),
        "flagged_same_session": sum(r["session_a"] == r["session_b"] for r in rows),
        "flagged_same_colour": sum(r["colour_a"] == r["colour_b"] for r in rows),
        "flagged_hp_ncc": {"max": max(r["hp_ncc"] for r in rows), "median": q([r["hp_ncc"] for r in rows], 50)},
        "flagged_cross_fold_hp_ncc_max": max((r["hp_ncc"] for r in rows if r["cross_fold"]), default=None),
        "reference_consecutive_same_sample": {"n": len(same), "p5": q(same, 5), "median": q(same, 50), "max": q(same, 100)},
        "reference_different_samples_same_session_colour": {"n": len(diff), "median": q(diff, 50), "p95": q(diff, 95),
                                                            "max": q(diff, 100)},
    }
    (args.audit_dir / "near_identical_followup.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
