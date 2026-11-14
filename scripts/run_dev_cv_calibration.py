"""Specimen-grouped cross-validated calibration of variant D on development sessions (protocol D-143).

Only development images of the v2 split are loaded: OK images of `model` and
`calibration` and the NG images of `excluded` from S04-S07. Test sessions
S08/S09 are never read (no image, label, score or map). The script stops after
the development analysis; applying the threshold to the test split is a
separate, approved step.

Steps: (0) refit the v2 model on its 80 `model` images and check that the run01
calibration scores are reproduced; (1) assign samples to k folds; (2) for each
fold, fit PatchCore on the OK images of the other folds and score the OK and NG
images of the held-out fold; (3) threshold = nearest-rank q95 of all
out-of-fold OK scores; (4) development metrics and pre-registered gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

from iad_w1.normal_calibration import smooth_map_3x3, upper_empirical_quantile


# --------------------------------------------------------------------------- pure helpers (unit tested)

def assign_folds(ok_counts: dict[str, int], ng_counts: dict[str, int], k: int) -> dict[str, int]:
    """Deterministic greedy assignment of samples to k folds, balancing OK then NG image counts."""
    samples = sorted(set(ok_counts) | set(ng_counts), key=lambda s: (-ok_counts.get(s, 0), -ng_counts.get(s, 0), s))
    ok, ng, result = [0] * k, [0] * k, {}
    for sample in samples:
        fold = min(range(k), key=lambda i: (ok[i], ng[i], i))
        result[sample] = fold
        ok[fold] += ok_counts.get(sample, 0)
        ng[fold] += ng_counts.get(sample, 0)
    return result


def select_development(metadata: dict[str, dict[str, str]], split_of: dict[str, str], config: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (ok_ids, ng_ids) of development images; refuse anything from a test session or the test split."""
    dev_sessions, test_sessions = set(config["development_sessions"]), set(config["test_sessions"])
    ok_splits, ng_splits = set(config["development_splits"]["ok"]), set(config["development_splits"]["ng"])
    ok_ids, ng_ids = [], []
    for image_id in sorted(metadata):
        session, split = metadata[image_id]["capture_session"], split_of[image_id]
        if session in test_sessions or split == "test":
            continue
        if session not in dev_sessions:
            raise ValueError(f"{image_id}: session {session} is neither development nor test")
        label = metadata[image_id]["label"]
        if split in ok_splits:
            if label != "OK":
                raise ValueError(f"{image_id}: split {split} must hold OK images, found {label}")
            ok_ids.append(image_id)
        elif split in ng_splits:
            if label != "NG":
                raise ValueError(f"{image_id}: split {split} must hold NG images, found {label}")
            ng_ids.append(image_id)
        else:
            raise ValueError(f"{image_id}: unexpected development split {split}")
    return ok_ids, ng_ids


def d_scores(maps: np.ndarray) -> np.ndarray:
    """Variant D image score: maximum of the fixed 3x3-smoothed anomaly map."""
    return np.asarray([float(smooth_map_3x3(item).max()) for item in maps])


def nested_fold_thresholds(ok_scores: np.ndarray, ok_folds: np.ndarray, k: int, quantile: float) -> dict[int, float]:
    """For each fold, the q95 nearest-rank threshold of the out-of-fold OK scores of all other folds."""
    return {f: upper_empirical_quantile(ok_scores[ok_folds != f], quantile) for f in range(k)}


def operating_counts(labels: np.ndarray, alerts: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((labels == 1) & (alerts == 1)))
    fp = int(np.sum((labels == 0) & (alerts == 1)))
    fn = int(np.sum((labels == 1) & (alerts == 0)))
    tn = int(np.sum((labels == 0) & (alerts == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan")}


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_dev_cv_v3.yaml")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from scipy.stats import spearmanr

    from run_internal_experiment import (cluster_bootstrap, fit_and_score, image_metrics, load_view, read_csv,
                                         sha256_file, to_tensor, write_rows)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_path = ROOT / config["base_config"]
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    split_dir, reference = ROOT / config["split_dir"], ROOT / config["reference_run"]
    ci, gates, k, seed = config["confidence_interval"], config["gates"], config["folds"]["k"], config["seed"]
    q = config["threshold_rule"]["quantile"]

    validation_path = split_dir / "split_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    metadata_path, assignments_path = split_dir / "metadata.csv", split_dir / "assignments.csv"
    if validation.get("integrity_status") != "PASS" or not validation.get("experiment_ready"):
        raise SystemExit("Split is not PASS/experiment_ready.")
    if validation["metadata_sha256"] != sha256_file(metadata_path) or validation["assignments_sha256"] != sha256_file(assignments_path):
        raise SystemExit("Split CSVs changed after validation.")
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {args.run_dir}")

    metadata = {row["image_id"]: row for row in read_csv(metadata_path)}
    split_of = {row["image_id"]: row["split"] for row in read_csv(assignments_path)}
    ok_ids, ng_ids = select_development(metadata, split_of, config)
    sample_of = {i: metadata[i]["sample_id"] for i in ok_ids + ng_ids}
    expected = config["expected"]
    if (len(ok_ids), len(ng_ids), len(set(sample_of.values()))) != (expected["ok_images"], expected["ng_images"], expected["samples"]):
        raise SystemExit(f"Unexpected development counts: {len(ok_ids)} OK, {len(ng_ids)} NG, {len(set(sample_of.values()))} samples")

    ok_counts: dict[str, int] = {}
    ng_counts: dict[str, int] = {}
    for i in ok_ids:
        ok_counts[sample_of[i]] = ok_counts.get(sample_of[i], 0) + 1
    for i in ng_ids:
        ng_counts[sample_of[i]] = ng_counts.get(sample_of[i], 0) + 1
    fold_of_sample = assign_folds(ok_counts, ng_counts, k)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run_dir.mkdir(parents=True)
    meta: dict[str, Any] = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        "official_run": True,
        "command": [sys.executable, *sys.argv],
        "config_sha256": sha256_file(args.config),
        "base_config_sha256": sha256_file(base_path),
        "split_validation_sha256": sha256_file(validation_path),
        "development_counts": {"ok": len(ok_ids), "ng": len(ng_ids), "samples": len(fold_of_sample)},
        "test_sessions_loaded": False,
        "device": str(device),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    meta_path = args.run_dir / "run_metadata.json"

    def save_meta() -> None:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_meta()
    fold_rows = []
    for f in range(k):
        members = sorted(s for s, v in fold_of_sample.items() if v == f)
        fold_rows.append({"fold": f, "samples": " ".join(members),
                          "ok_images": sum(ok_counts.get(s, 0) for s in members),
                          "ng_images": sum(ng_counts.get(s, 0) for s in members)})
    write_rows(args.run_dir / "folds.csv", fold_rows)

    # Preprocess development images only (ROI-v0.1, same path as the v2 run).
    size, roi = tuple(base["input_size"]), base["variants"]["B"]["roi"]
    tensors = {i: to_tensor(load_view(Path(metadata[i]["image_path"]), "roi", roi), size) for i in ok_ids + ng_ids}

    # Gate 0: reproduce run01 calibration D scores with the v2 model images.
    model_ids = sorted(i for i in ok_ids if split_of[i] == "model")
    cal_ids = sorted(i for i in ok_ids if split_of[i] == "calibration")
    reference_npz = np.load(reference / "raw_patchcore_roi_seed42.npz")
    reference_cal_ids = [str(x) for x in reference_npz["calibration_ids"]]
    if reference_cal_ids != cal_ids:
        raise SystemExit("Calibration ids differ from the reference run.")
    reference_cal = d_scores(reference_npz["calibration_maps"])
    refit = fit_and_score("patchcore", base, seed, [tensors[i] for i in model_ids],
                          {"calibration": [tensors[i] for i in cal_ids]}, device)
    final_cal = d_scores(refit["calibration"]["maps"])
    deviation = float(np.max(np.abs(final_cal - reference_cal) / np.abs(reference_cal)))
    reproduced_threshold = upper_empirical_quantile(final_cal, q)
    gate0 = deviation <= gates["reproduction_max_relative_deviation"]
    meta["gate0"] = {"max_relative_deviation": deviation, "reproduced_threshold": reproduced_threshold,
                     "reference_threshold": config["reference_threshold_d"], "pass": gate0,
                     "fit_seconds": refit["fit_seconds"]}
    save_meta()
    if not gate0:
        meta["status"] = "stopped_gate0"
        save_meta()
        raise SystemExit(f"Gate 0 failed: max relative deviation {deviation:.5f}")
    print(f"gate0 pass: deviation {deviation:.2e}, threshold {reproduced_threshold:.4f}", flush=True)

    # Cross-validated out-of-fold scores.
    oof: dict[str, float] = {}
    timing = {}
    for f in range(k):
        train = [tensors[i] for i in ok_ids if fold_of_sample[sample_of[i]] != f]
        held = {"ok": [i for i in ok_ids if fold_of_sample[sample_of[i]] == f],
                "ng": [i for i in ng_ids if fold_of_sample[sample_of[i]] == f]}
        sets = {name: [tensors[i] for i in ids] for name, ids in held.items() if ids}
        outputs = fit_and_score("patchcore", base, seed, train, sets, device)
        for name, ids in held.items():
            if ids:
                for image_id, score in zip(ids, d_scores(outputs[name]["maps"])):
                    oof[image_id] = float(score)
        timing[f"fold{f}"] = {"train_images": len(train), "fit_seconds": outputs["fit_seconds"],
                              "memory_bank_shape": outputs.get("memory_bank_shape")}
        print(f"fold {f}: train {len(train)} OK, held {len(held['ok'])} OK + {len(held['ng'])} NG, fit {outputs['fit_seconds']:.1f}s", flush=True)
    meta["timing"] = timing

    all_ids = ok_ids + ng_ids
    labels = np.asarray([0] * len(ok_ids) + [1] * len(ng_ids), dtype=np.uint8)
    scores = np.asarray([oof[i] for i in all_ids])
    groups = np.asarray([sample_of[i] for i in all_ids])
    folds = np.asarray([fold_of_sample[sample_of[i]] for i in all_ids])
    ok_scores, ok_folds = scores[labels == 0], folds[labels == 0]
    np.savez_compressed(args.run_dir / "oof_scores.npz", image_ids=np.asarray(all_ids), labels=labels,
                        scores=scores, folds=folds, groups=groups)
    write_rows(args.run_dir / "oof_scores.csv", [
        {"image_id": i, "sample_id": sample_of[i], "session": metadata[i]["capture_session"], "v2_split": split_of[i],
         "label": "NG" if labels[n] else "OK", "fold": int(folds[n]), "d_score_oof": float(scores[n])}
        for n, i in enumerate(all_ids)])

    # (3) Threshold v3 from all out-of-fold OK scores.
    threshold_v3 = upper_empirical_quantile(ok_scores, q)
    rank = int(np.ceil(q * ok_scores.size))
    order = np.argsort(-ok_scores)  # ok_scores follow the order of ok_ids
    top_ok = [{"rank_from_top": r + 1, "image_id": ok_ids[j], "sample_id": sample_of[ok_ids[j]],
               "d_score_oof": float(ok_scores[j])} for r, j in enumerate(order[:8])]

    # (a) Ranking on development data.
    ranking = image_metrics(labels, scores, None)
    ranking_ci = cluster_bootstrap(groups, lambda idx: image_metrics(labels[idx], scores[idx], None),
                                   ci["resamples"], ci["level"], ci["seed"])

    def operating(alerts: np.ndarray) -> dict[str, Any]:
        point = operating_counts(labels, alerts)

        def stat(idx: np.ndarray) -> dict[str, float]:
            counts = operating_counts(labels[idx], alerts[idx])
            if not (np.isfinite(counts["recall"]) and np.isfinite(counts["fpr"])):
                raise ValueError("Resample holds one class only.")
            return {"recall": counts["recall"], "fpr": counts["fpr"]}

        boot = cluster_bootstrap(groups, stat, ci["resamples"], ci["level"], ci["seed"])
        return {**point, "ci": boot["intervals"], "ci_valid_resamples": boot["valid_resamples"]}

    # (b) Nested cross-validated operating point: each fold uses the threshold of the other folds' OK scores.
    fold_thresholds = nested_fold_thresholds(ok_scores, ok_folds, k, q)
    nested_alerts = np.asarray([1 if scores[n] > fold_thresholds[int(folds[n])] else 0 for n in range(len(scores))], dtype=np.uint8)
    nested = operating(nested_alerts)
    # (c) Threshold v3 on the same out-of-fold scores (OK part is in-sample by construction).
    at_v3 = operating((scores > threshold_v3).astype(np.uint8))
    # (f) Reference v2 threshold on out-of-fold scores (scale differs slightly; descriptive only).
    at_v2 = operating((scores > config["reference_threshold_d"]).astype(np.uint8))

    # (d) Scale check on the 25 calibration images: out-of-fold vs final-model (gate 0 refit) scores.
    cal_oof = np.asarray([oof[i] for i in cal_ids])
    relative = (cal_oof - final_cal) / final_cal
    rho = float(spearmanr(cal_oof, final_cal).statistic)
    scale = {"median_relative_difference": float(np.median(relative)), "min": float(relative.min()),
             "max": float(relative.max()), "spearman": rho,
             "median_oof": float(np.median(cal_oof)), "median_final": float(np.median(final_cal))}

    # (e) Per-sample summary.
    sample_rows = []
    for s in sorted(fold_of_sample):
        ok_s = scores[(groups == s) & (labels == 0)]
        ng_s = scores[(groups == s) & (labels == 1)]
        sample_rows.append({"sample_id": s, "fold": fold_of_sample[s], "n_ok": int(ok_s.size), "n_ng": int(ng_s.size),
                            "ok_median": float(np.median(ok_s)) if ok_s.size else "", "ok_max": float(ok_s.max()) if ok_s.size else "",
                            "ng_median": float(np.median(ng_s)) if ng_s.size else "", "ng_max": float(ng_s.max()) if ng_s.size else ""})
    write_rows(args.run_dir / "per_sample.csv", sample_rows)
    write_rows(args.run_dir / "nested_fold_thresholds.csv", [
        {"fold": f, "threshold_from_other_folds": t,
         **operating_counts(labels[folds == f], nested_alerts[folds == f])} for f, t in fold_thresholds.items()])

    gate_results = {
        "gate0_reproduction": gate0,
        "threshold_below_reference": threshold_v3 < config["reference_threshold_d"],
        "cv_fpr_within_limit": nested["fpr"] <= gates["max_cv_fpr"],
        "scale_within_limit": abs(scale["median_relative_difference"]) <= gates["max_abs_median_relative_scale_difference"],
    }
    summary = {
        "threshold_v3": threshold_v3,
        "threshold_rank": f"{rank}/{ok_scores.size}",
        "reference_threshold_d": config["reference_threshold_d"],
        "top_ok_scores": top_ok,
        "ok_median": float(np.median(ok_scores)), "ng_median": float(np.median(scores[labels == 1])),
        "ranking": {**ranking, "ci": ranking_ci["intervals"], "ci_valid_resamples": ranking_ci["valid_resamples"]},
        "nested_cv_operating": nested,
        "fold_thresholds": fold_thresholds,
        "at_threshold_v3": at_v3,
        "at_reference_threshold": at_v2,
        "scale_check": scale,
        "gates": gate_results,
        "eligible_for_test_application": all(gate_results.values()),
        "test_application_performed": False,
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    save_meta()
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
