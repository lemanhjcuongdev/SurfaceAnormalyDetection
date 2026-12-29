"""Data-leakage audit of the internal manifest and the colour-stratified rotation (W9, D-185).

Checks, without changing any model or threshold:
1. manifest integrity: unique image ids and paths, every file exists, its SHA-256 matches the manifest;
2. exact duplicates: no two image ids share the same file content;
3. near-identical frames across different samples (re-saved copies or burst frames filed under another
   sample id), from 128 x 96 grayscale thumbnails;
4. folds: every sample in exactly one fold, all images of a sample in that fold;
5. roles per run, rebuilt from the locked rules (model = OK images of the three model folds; calibration =
   OK images of fold r+1 whose colour is among the run's model colours, not S06; test = all of fold r):
   no image in two roles, no sample shared between the test fold and the model/calibration folds,
   counts equal to the ones the run recorded, every image tested exactly once;
6. v5 inner selection used only NG images outside the test fold (count rebuilt and compared);
7. the EfficientAD-S run used the same folds;
8. the public MVTec AD `tile` manifest: splits disjoint by path and content, no file shared with the
   internal data.
Images are read only to hash them and to build small thumbnails; nothing is displayed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S06 = "S06"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thumb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    if img.shape[0] < img.shape[1]:  # same orientation for every frame
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(img, (96, 128), interpolation=cv2.INTER_AREA).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/manifests/internal_v2/metadata.csv")
    parser.add_argument("--v3-run", type=Path, default=ROOT / "runs/internal_cv_v3/20261113-run01")
    parser.add_argument("--v5-run", type=Path, default=ROOT / "runs/internal_cv_v5/20261114-run01")
    parser.add_argument("--effad-run", type=Path, default=ROOT / "runs/internal_cv_v3/20261116-efficientad01")
    parser.add_argument("--mvtec-manifest", type=Path, default=ROOT / "data/manifests/mvtec_tile_w1_seed42.csv")
    parser.add_argument("--near-mad", type=float, default=2.0, help="mean absolute grey-level difference flagged as near-identical")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    checks: dict[str, dict] = {}

    def check(name: str, ok: bool, **detail) -> None:
        checks[name] = {"pass": bool(ok), **detail}
        print(("PASS " if ok else "FAIL ") + name, json.dumps(detail, ensure_ascii=False)[:300])

    meta = read(args.metadata)
    ids = [m["image_id"] for m in meta]
    paths = [m["image_path"] for m in meta]
    check("1a unique image ids", len(set(ids)) == len(ids), images=len(ids))
    check("1b unique paths", len(set(paths)) == len(paths))
    missing = [m["image_id"] for m in meta if not Path(m["image_path"]).is_file()]
    check("1c files exist", not missing, missing=missing)
    actual = {m["image_id"]: sha256(Path(m["image_path"])) for m in meta if m["image_id"] not in missing}
    mismatch = [i for i, m in zip(ids, meta) if i in actual and actual[i] != m["image_sha256"].lower()]
    check("1d sha256 matches manifest", not mismatch, mismatched=mismatch)
    by_hash = defaultdict(list)
    for i, h in actual.items():
        by_hash[h].append(i)
    dups = [v for v in by_hash.values() if len(v) > 1]
    check("2 no exact duplicate files", not dups, duplicate_groups=dups)
    labels = Counter(m["label"] for m in meta)
    check("1e labels OK/NG only", set(labels) <= {"OK", "NG"}, counts=dict(labels))

    # near-identical frames across different samples
    sample_of = {m["image_id"]: m["sample_id"] for m in meta}
    th = {i: thumb(Path(m["image_path"])) for i, m in zip(ids, meta)}
    keys = list(th)
    stack = np.stack([th[k] for k in keys]).reshape(len(keys), -1)
    near, within_min, across_min = [], [], []
    for a in range(len(keys)):
        mad = np.abs(stack[a + 1:] - stack[a]).mean(axis=1)
        for off, d in enumerate(mad):
            b = a + 1 + off
            same = sample_of[keys[a]] == sample_of[keys[b]]
            (within_min if same else across_min).append(float(d))
            if not same and d < args.near_mad:
                near.append({"image_a": keys[a], "sample_a": sample_of[keys[a]], "image_b": keys[b],
                             "sample_b": sample_of[keys[b]], "mad": round(float(d), 3)})
    with (args.out_dir / "near_identical_pairs.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_a", "sample_a", "image_b", "sample_b", "mad"])
        w.writeheader()
        w.writerows(near)
    check("3 no near-identical frames across samples", not near, flagged_pairs=len(near),
          threshold_mad=args.near_mad, min_mad_across_samples=round(min(across_min), 3),
          min_mad_within_sample=round(min(within_min), 3) if within_min else None,
          p1_mad_across_samples=round(float(np.percentile(across_min, 1)), 3))

    # folds and roles
    folds = {r["sample_id"]: int(r["fold"]) for r in read(args.v3_run / "folds.csv")}
    no_fold = sorted({s for s in sample_of.values() if s not in folds})
    check("4a every sample has one fold", not no_fold and len(folds) == len(set(sample_of.values())),
          samples=len(folds), without_fold=no_fold)
    per_image = {r["image_id"]: r for r in read(args.v3_run / "per_image.csv")}
    tested = Counter(r["image_id"] for r in read(args.v3_run / "per_image.csv"))
    check("5a every image tested exactly once", set(tested) == set(ids) and set(tested.values()) == {1},
          tested=len(tested))
    wrong_run = [i for i, r in per_image.items() if int(r["run"]) != folds[r["sample_id"]]]
    check("4b test run equals the fold of the sample", not wrong_run, wrong=wrong_run)
    colour = {i: per_image[i]["colour"] for i in ids}
    session = {i: per_image[i]["session"] for i in ids}
    label = {m["image_id"]: m["label"] for m in meta}
    runs = read(args.v3_run / "runs.csv")
    v5_runs = {int(r["run"]): r for r in read(args.v5_run / "runs.csv")}
    k = 5
    role_rows, problems = [], []
    for r in runs:
        run = int(r["run"])
        test_f, cal_f = run, (run + 1) % k
        model_f = [f for f in range(k) if f not in (test_f, cal_f)]
        model = [i for i in ids if folds[sample_of[i]] in model_f and label[i] == "OK"]
        model_colours = {colour[i] for i in model}
        calib = [i for i in ids if folds[sample_of[i]] == cal_f and label[i] == "OK"
                 and colour[i] in model_colours and session[i] != S06]
        test = [i for i in ids if folds[sample_of[i]] == test_f]
        inner_ng = [i for i in ids if folds[sample_of[i]] in model_f + [cal_f] and label[i] == "NG"
                    and colour[i] in model_colours]
        sets = {"model": set(model), "calibration": set(calib), "test": set(test)}
        overlap = {f"{a}&{b}": sorted(sets[a] & sets[b]) for a in sets for b in sets if a < b and sets[a] & sets[b]}
        test_samples = {sample_of[i] for i in test}
        shared = sorted(test_samples & {sample_of[i] for i in model + calib + inner_ng})
        counts_ok = (len(model) == int(r["model_images"]) and len(calib) == int(r["calibration_images"])
                     and len(test) == int(r["test_images"]))
        inner_ok = len(inner_ng) == int(v5_runs[run]["inner_ng_images"]) and not (set(inner_ng) & set(test))
        if overlap or shared or not counts_ok or not inner_ok:
            problems.append(run)
        role_rows.append({"run": run, "model_images": len(model), "recorded_model": r["model_images"],
                          "calibration_images": len(calib), "recorded_calibration": r["calibration_images"],
                          "test_images": len(test), "recorded_test": r["test_images"],
                          "v5_inner_ng": len(inner_ng), "recorded_v5_inner_ng": v5_runs[run]["inner_ng_images"],
                          "role_overlap": json.dumps(overlap), "samples_shared_with_test": " ".join(shared)})
    with (args.out_dir / "roles.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(role_rows[0]))
        w.writeheader()
        w.writerows(role_rows)
    check("5b roles disjoint, no sample shared with test, counts as recorded", not problems, runs_with_problems=problems)
    check("6 v5 inner selection used no test-fold image", all(
        row["v5_inner_ng"] == int(row["recorded_v5_inner_ng"]) for row in role_rows), see="roles.csv")

    effad = read(args.effad_run / "runs.csv") if (args.effad_run / "runs.csv").exists() else []
    same = all(int(e["model_images"]) == int(r["model_images"]) and int(e["calibration_images"]) == int(r["calibration_images"])
               and int(e["test_images"]) == int(r["test_images"]) for e, r in zip(effad, runs)) and len(effad) == len(runs)
    check("7 EfficientAD-S run used the same roles", same, runs=len(effad))

    # public data
    mv = read(args.mvtec_manifest)
    tile_root = Path(json.loads(args.mvtec_manifest.with_suffix(".summary.json").read_text(encoding="utf-8"))["tile_root"])
    by_split = defaultdict(set)
    for row in mv:
        by_split[row["split"]].add(row["image_relative_path"])
    path_overlap = {f"{a}&{b}": len(by_split[a] & by_split[b]) for a in by_split for b in by_split
                    if a < b and by_split[a] & by_split[b]}
    check("8a MVTec splits disjoint by path", not path_overlap, splits={s: len(v) for s, v in by_split.items()},
          overlap=path_overlap)
    mv_hash, bad = {}, []
    for row in mv:
        p = tile_root / row["image_relative_path"]
        h = sha256(p) if p.is_file() else None
        mv_hash[row["image_relative_path"]] = h
        if h is None or h != row["image_sha256"].lower():
            bad.append(row["image_relative_path"])
    content = defaultdict(set)
    for row in mv:
        content[row["image_sha256"].lower()].add(row["split"])
    cross = sum(1 for v in content.values() if len(v) > 1)
    check("8b MVTec files match manifest hashes, splits disjoint by content", not bad and cross == 0,
          tile_root=str(tile_root), files=len(mv), missing_or_mismatch=len(bad), files_in_two_splits=cross)
    check("8c no file shared between MVTec and internal data", not (set(mv_hash.values()) & set(actual.values())))

    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "metadata": str(args.metadata),
               "metadata_sha256": sha256(args.metadata), "v3_run": str(args.v3_run), "v5_run": str(args.v5_run),
               "effad_run": str(args.effad_run), "mvtec_manifest": str(args.mvtec_manifest),
               "all_pass": all(c["pass"] for c in checks.values()), "checks": checks}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ALL PASS" if summary["all_pass"] else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
