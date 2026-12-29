"""Colour-stratified five-fold rotation over all internal images (protocol D-151).

Every physical sample (sample_id) goes to one of five folds, stratified by its paint colour and
finish. Run r tests fold r, sets the thresholds on fold (r + 1) mod 5 and builds the models on the
other three folds, so every image is tested exactly once by models that never saw its sample.
Thresholds use only OK calibration images whose colour occurs among that run's model images and
never S06 images (auto exposure). Labels of test images are read only after every run has frozen
its thresholds; they are used for metrics only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

from iad_w1.normal_calibration import upper_empirical_quantile

S06 = "20261016-S06"


# --------------------------------------------------------------------------- pure helpers (unit tested)

def primary_colours(ok_colours: dict[str, list[str]]) -> dict[str, str]:
    """Most frequent colour among the OK images of each sample; ties go to the alphabetically first."""
    out = {}
    for sample, colours in ok_colours.items():
        counts = Counter(colours)
        best = max(counts.values())
        out[sample] = sorted(c for c, n in counts.items() if n == best)[0]
    return out


def assign_colour_folds(samples: dict[str, tuple[str, int, int]], k: int) -> dict[str, int]:
    """Deterministic colour-stratified assignment that balances OK images. samples: id -> (colour, n_ok, n_ng).

    Samples are taken by OK count, then NG count (both descending), then id; each goes to the fold
    holding the fewest samples of its colour, then the fewest OK images, then the fewest NG images,
    then the lowest index. OK balance keeps model and calibration sets comparable across runs; NG
    images are tested once whatever their fold, so their balance matters less.
    """
    per_stratum: dict[str, list[int]] = defaultdict(lambda: [0] * k)
    ng, ok, out = [0] * k, [0] * k, {}
    for sample in sorted(samples, key=lambda s: (-samples[s][1], -samples[s][2], s)):
        colour = samples[sample][0]
        fold = min(range(k), key=lambda i: (per_stratum[colour][i], ok[i], ng[i], i))
        out[sample] = fold
        per_stratum[colour][fold] += 1
        ok[fold] += samples[sample][1]
        ng[fold] += samples[sample][2]
    return out


def run_roles(r: int, k: int) -> tuple[int, int, list[int]]:
    """(test fold, calibration fold, model folds) of run r."""
    test, calibration = r, (r + 1) % k
    return test, calibration, [f for f in range(k) if f not in (test, calibration)]


def operating(labels: np.ndarray, alerts: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((labels == 1) & (alerts == 1)))
    fp = int(np.sum((labels == 0) & (alerts == 1)))
    fn = int(np.sum((labels == 1) & (alerts == 0)))
    tn = int(np.sum((labels == 0) & (alerts == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": recall,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"), "precision": precision,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall and np.isfinite(recall) else 0.0}


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v3.yaml")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--folds-only", action="store_true", help="Write the fold table and stop; no model is built.")
    args = parser.parse_args()

    from run_dev_cv_calibration import d_scores
    from run_internal_experiment import (cluster_bootstrap, fit_and_score, image_metrics, load_view, read_csv,
                                         sha256_file, to_tensor, write_rows)
    from run_internal_failure_analysis import registry_rows

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_path = ROOT / config["base_config"]
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    k, seed, q, ci = config["folds"]["k"], config["seed"], config["threshold_rule"]["quantile"], config["confidence_interval"]
    unknown = config["unknown_colour"]
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {args.run_dir}")

    meta_path, reg_path = ROOT / config["metadata"], ROOT / config["registry"]
    metadata = {r["image_id"]: r for r in read_csv(meta_path)}
    registry = registry_rows(reg_path)
    ids = sorted(metadata)
    if Counter(metadata[i]["label"] for i in ids) != Counter(config.get("expected_labels", {"OK": 191, "NG": 61})):
        raise SystemExit("Unexpected label counts.")

    ok_colours: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        if metadata[i]["label"] == "OK":
            colour = registry.get(i, {}).get("color_finish", "")
            if not colour:
                raise SystemExit(f"OK image without colour: {i}")
            ok_colours[metadata[i]["sample_id"]].append(colour)
    primary = primary_colours(ok_colours)
    colour_of = {i: registry[i]["color_finish"] if metadata[i]["label"] == "OK" else primary.get(metadata[i]["sample_id"], unknown)
                 for i in ids}
    samples: dict[str, tuple[str, int, int]] = {}
    for i in ids:
        s = metadata[i]["sample_id"]
        colour, n_ok, n_ng = samples.get(s, (primary.get(s, unknown), 0, 0))
        samples[s] = (colour, n_ok + (metadata[i]["label"] == "OK"), n_ng + (metadata[i]["label"] == "NG"))
    fold_of = assign_colour_folds(samples, k)

    args.run_dir.mkdir(parents=True)
    write_rows(args.run_dir / "folds.csv", [
        {"sample_id": s, "colour": samples[s][0], "ok_images": samples[s][1], "ng_images": samples[s][2], "fold": fold_of[s]}
        for s in sorted(samples, key=lambda s: (fold_of[s], s))])
    fold_summary = []
    for f in range(k):
        members = [s for s in samples if fold_of[s] == f]
        fold_summary.append({"fold": f, "samples": len(members), "ok": sum(samples[s][1] for s in members),
                             "ng": sum(samples[s][2] for s in members),
                             "colours": dict(Counter(samples[s][0] for s in members))})
    print(json.dumps(fold_summary, ensure_ascii=False))
    meta: dict[str, Any] = {
        "status": "folds_written", "started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": config["protocol"],
        "command": [sys.executable, *sys.argv], "config_sha256": sha256_file(args.config),
        "base_config_sha256": sha256_file(base_path), "metadata_sha256": sha256_file(meta_path),
        "registry_sha256": sha256_file(reg_path), "fold_summary": fold_summary,
    }
    meta_path_out = args.run_dir / "run_metadata.json"

    def save_meta() -> None:
        meta_path_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_meta()
    if args.folds_only:
        return

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta.update({"status": "running", "official_run": True, "device": str(device), "torch": torch.__version__,
                 "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None})
    save_meta()

    size, roi = tuple(base["input_size"]), base["variants"]["B"]["roi"]
    views: dict[str, dict[str, Any]] = {"roi": {}, "full_frame": {}}
    for i in ids:
        path = Path(metadata[i]["image_path"])
        views["roi"][i] = to_tensor(load_view(path, "roi", roi), size)
        views["full_frame"][i] = to_tensor(load_view(path, "full_frame", None), size)

    records: dict[str, dict[str, Any]] = {}
    run_rows = []
    for r in range(k):
        test_f, cal_f, model_fs = run_roles(r, k)
        fold_ids = lambda folds: [i for i in ids if fold_of[metadata[i]["sample_id"]] in folds]  # noqa: E731
        model_ids = [i for i in fold_ids(model_fs) if metadata[i]["label"] == "OK"]
        model_colours = {colour_of[i] for i in model_ids}
        cal_ids = [i for i in fold_ids([cal_f]) if metadata[i]["label"] == "OK"
                   and metadata[i]["capture_session"] != S06 and colour_of[i] in model_colours]
        test_ids = fold_ids([test_f])
        if not cal_ids:
            raise SystemExit(f"Run {r}: empty calibration set")
        roi_sets = {"calibration": [views["roi"][i] for i in cal_ids], "test": [views["roi"][i] for i in test_ids]}
        pc = fit_and_score("patchcore", base, seed, [views["roi"][i] for i in model_ids], roi_sets, device)
        full = fit_and_score("patchcore", base, seed, [views["full_frame"][i] for i in model_ids],
                             {"test": [views["full_frame"][i] for i in test_ids]}, device)
        pd = fit_and_score("padim", base, seed, [views["roi"][i] for i in model_ids], roi_sets, device)
        d_cal, d_test = d_scores(pc["calibration"]["maps"]), d_scores(pc["test"]["maps"])
        thr = {"C": upper_empirical_quantile(pc["calibration"]["scores"], q), "D": upper_empirical_quantile(d_cal, q),
               "E": upper_empirical_quantile(pd["calibration"]["scores"], q)}
        np.savez_compressed(args.run_dir / f"run{r}_outputs.npz", test_ids=np.asarray(test_ids), cal_ids=np.asarray(cal_ids),
                            patchcore_test_maps=pc["test"]["maps"].astype(np.float16),
                            padim_test_maps=pd["test"]["maps"].astype(np.float16),
                            cal_scores_c=pc["calibration"]["scores"], cal_scores_d=d_cal,
                            cal_scores_e=pd["calibration"]["scores"])
        run_rows.append({"run": r, "test_fold": test_f, "calibration_fold": cal_f, "model_folds": " ".join(map(str, model_fs)),
                         "model_images": len(model_ids), "calibration_images": len(cal_ids), "test_images": len(test_ids),
                         "model_colours": " ".join(sorted(model_colours)),
                         "calibration_colours": json.dumps(dict(Counter(colour_of[i] for i in cal_ids)), ensure_ascii=False),
                         "threshold_C": thr["C"], "threshold_D": thr["D"], "threshold_E": thr["E"],
                         "fit_seconds_roi": pc["fit_seconds"], "fit_seconds_full": full["fit_seconds"],
                         "memory_bank": "x".join(map(str, pc.get("memory_bank_shape", [])))})
        for n, i in enumerate(test_ids):
            records[i] = {"run": r, "fold": test_f, "enrolled": colour_of[i] in model_colours,
                          "A": float(full["test"]["scores"][n]), "B": float(pc["test"]["scores"][n]),
                          "D": float(d_test[n]), "E": float(pd["test"]["scores"][n]),
                          "thr_C": thr["C"], "thr_D": thr["D"], "thr_E": thr["E"]}
        print(f"run {r}: model {len(model_ids)}, calibration {len(cal_ids)}, test {len(test_ids)}; "
              f"thresholds C {thr['C']:.2f} D {thr['D']:.2f} E {thr['E']:.2f}", flush=True)
    write_rows(args.run_dir / "runs.csv", run_rows)
    meta["status"] = "thresholds_frozen"
    save_meta()

    # ------------------------------------------------------------------ evaluation (labels read here)
    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    sessions = np.asarray([metadata[i]["capture_session"][-3:] for i in ids])
    colours = np.asarray([colour_of[i] for i in ids])
    enrolled = np.asarray([records[i]["enrolled"] for i in ids])
    score = {v: np.asarray([records[i][v] for i in ids]) for v in "ABDE"}
    alerts = {"C": (score["B"] > np.asarray([records[i]["thr_C"] for i in ids])).astype(np.uint8),
              "D": (score["D"] > np.asarray([records[i]["thr_D"] for i in ids])).astype(np.uint8),
              "E": (score["E"] > np.asarray([records[i]["thr_E"] for i in ids])).astype(np.uint8)}
    write_rows(args.run_dir / "per_image.csv", [
        {"image_id": i, "sample_id": groups[n], "session": sessions[n], "colour": colours[n],
         "label": "NG" if labels[n] else "OK", "run": records[i]["run"], "enrolled": bool(enrolled[n]),
         "score_A": score["A"][n], "score_B": score["B"][n], "score_D": score["D"][n], "score_E": score["E"][n],
         "threshold_C": records[i]["thr_C"], "threshold_D": records[i]["thr_D"], "threshold_E": records[i]["thr_E"],
         "alert_C": int(alerts["C"][n]), "alert_D": int(alerts["D"][n]), "alert_E": int(alerts["E"][n])}
        for n, i in enumerate(ids)])

    def boot(mask: np.ndarray, statistic) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return cluster_bootstrap(groups[idx], lambda sub: statistic(idx[sub]), ci["resamples"], ci["level"], ci["seed"])

    def ranking(mask: np.ndarray, variant: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        point = image_metrics(labels[idx], score[variant][idx], None)
        return {**point, "ci": boot(mask, lambda j: image_metrics(labels[j], score[variant][j], None))["intervals"]}

    def op(mask: np.ndarray, variant: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        point = operating(labels[idx], alerts[variant][idx])

        def stat(j: np.ndarray) -> dict[str, float]:
            out = operating(labels[j], alerts[variant][j])
            if not (np.isfinite(out["recall"]) and np.isfinite(out["fpr"])):
                raise ValueError("one class")
            return {"recall": out["recall"], "fpr": out["fpr"]}

        return {**point, "ci": boot(mask, stat)["intervals"]}

    def paired(mask: np.ndarray, later: str, earlier: str) -> dict[str, Any]:
        def stat(j: np.ndarray) -> dict[str, float]:
            a, b = image_metrics(labels[j], score[later][j], None), image_metrics(labels[j], score[earlier][j], None)
            return {key: a[key] - b[key] for key in a}

        point = stat(np.flatnonzero(mask))
        return {**point, "ci": boot(mask, stat)["intervals"]}

    subsets = {"enrolled": enrolled, "all": np.ones(len(ids), dtype=bool)}
    summary: dict[str, Any] = {"counts": {}, "ranking": {}, "operating": {}, "paired": {}}
    for name, mask in subsets.items():
        summary["counts"][name] = {"ok": int(((labels == 0) & mask).sum()), "ng": int(((labels == 1) & mask).sum()),
                                   "samples": int(np.unique(groups[mask]).size),
                                   "ng_samples": int(np.unique(groups[mask & (labels == 1)]).size)}
        summary["ranking"][name] = {v: ranking(mask, v) for v in "ABDE"}
        summary["operating"][name] = {v: op(mask, v) for v in "CDE"}
        summary["paired"][name] = {"B-A": paired(mask, "B", "A"), "D-B": paired(mask, "D", "B"), "D-E": paired(mask, "D", "E")}
    summary["thresholds"] = {row["run"]: {v: row[f"threshold_{v}"] for v in "CDE"} for row in run_rows}

    colour_rows, session_rows = [], []
    for colour in sorted(set(colours)):
        m = colours == colour
        for subset_name, mask in (("enrolled", m & enrolled), ("not_enrolled", m & ~enrolled)):
            if mask.any():
                row = {"colour": colour, "subset": subset_name, "ok": int(((labels == 0) & mask).sum()),
                       "ng": int(((labels == 1) & mask).sum()), "samples": int(np.unique(groups[mask]).size)}
                for v in "DE":
                    o = operating(labels[mask], alerts[v][mask])
                    row.update({f"{v}_tp": o["tp"], f"{v}_fp": o["fp"]})
                colour_rows.append(row)
    for session in sorted(set(sessions)):
        m = sessions == session
        row = {"session": session, "ok": int(((labels == 0) & m).sum()), "ng": int(((labels == 1) & m).sum()),
               "enrolled_ok": int(((labels == 0) & m & enrolled).sum()), "enrolled_ng": int(((labels == 1) & m & enrolled).sum())}
        for v in "DE":
            o = operating(labels[m & enrolled], alerts[v][m & enrolled])
            row.update({f"{v}_tp_enrolled": o["tp"], f"{v}_fp_enrolled": o["fp"]})
        if 0 < labels[m].sum() < m.sum():
            row["D_auroc_all"] = image_metrics(labels[m], score["D"][m], None)["image_auroc"]
        session_rows.append(row)
    write_rows(args.run_dir / "per_colour.csv", colour_rows)
    write_rows(args.run_dir / "per_session.csv", session_rows)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n",
                                               encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    save_meta()
    print(json.dumps({"counts": summary["counts"], "operating_enrolled": summary["operating"]["enrolled"]},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
