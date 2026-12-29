"""EfficientAD-S on the colour-stratified five-fold rotation (protocol D-174): variant F on the new split.

Folds, roles, calibration rule and enrolment flag are those of D-151 (the folds must reproduce the
main v3 run). For run r the student and autoencoder are trained from scratch on the OK images of the
three model folds, the map-normalisation quantiles and the image thresholds (q95, and q90 as the
descriptive second operating point) come from the run's calibration images only, and the test fold
is scored once. One fixed configuration (D-109), so nothing is selected. Each finished run is saved,
and `--resume` continues after an interruption without retraining finished runs. Test labels are
read only after all five runs have frozen their thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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


def finished_runs(run_dir: Path, k: int) -> list[int]:
    """Runs whose completion marker and outputs both exist (the marker is written last)."""
    return [r for r in range(k) if (run_dir / f"run{r}_done.json").is_file() and (run_dir / f"run{r}_outputs.npz").is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v3_efficientad.yaml")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue in a non-empty run directory, skipping finished runs.")
    parser.add_argument("--steps", type=int, help="Override for smoke runs only; recorded in metadata.")
    parser.add_argument("--only-runs", type=int, nargs="*", help="Smoke runs only: train just these runs and skip evaluation.")
    args = parser.parse_args()

    import torch

    from run_internal_cv_v3 import S06, assign_colour_folds, operating, primary_colours, run_roles
    from run_internal_cv_v5 import auroc
    from run_internal_efficientad import score, to_unit_tensor, train_efficientad
    from run_internal_experiment import cluster_bootstrap, image_metrics, load_view, read_csv, sha256_file, write_rows
    from run_internal_failure_analysis import registry_rows
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3_path = ROOT / config["v3_config"]
    v3 = yaml.safe_load(v3_path.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    params = config["efficientad"]
    k, ci, unknown = v3["folds"]["k"], v3["confidence_interval"], v3["unknown_colour"]
    q, q2 = v3["threshold_rule"]["quantile"], config["secondary_quantile"]
    steps = args.steps or params["steps"]
    official = args.steps is None and args.only_runs is None
    size, roi, v3_run = tuple(base["input_size"]), config["variant"]["F"]["roi"], ROOT / config["v3_run"]
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Run directory must be empty (or pass --resume): {args.run_dir}")

    meta_path, reg_path = ROOT / v3["metadata"], ROOT / v3["registry"]
    metadata = {r["image_id"]: r for r in read_csv(meta_path)}
    registry = registry_rows(reg_path)
    ids = sorted(metadata)
    if Counter(metadata[i]["label"] for i in ids) != Counter(v3.get("expected_labels", {"OK": 191, "NG": 61})):
        raise SystemExit("Unexpected label counts.")
    ok_colours: dict[str, list[str]] = {}
    for i in ids:
        if metadata[i]["label"] == "OK":
            ok_colours.setdefault(metadata[i]["sample_id"], []).append(registry[i]["color_finish"])
    primary = primary_colours(ok_colours)
    colour_of = {i: registry[i]["color_finish"] if metadata[i]["label"] == "OK" else primary.get(metadata[i]["sample_id"], unknown)
                 for i in ids}
    samples: dict[str, tuple[str, int, int]] = {}
    for i in ids:
        s = metadata[i]["sample_id"]
        colour, n_ok, n_ng = samples.get(s, (primary.get(s, unknown), 0, 0))
        samples[s] = (colour, n_ok + (metadata[i]["label"] == "OK"), n_ng + (metadata[i]["label"] == "NG"))
    fold_of = assign_colour_folds(samples, k)
    if fold_of != {r["sample_id"]: int(r["fold"]) for r in read_csv(v3_run / "folds.csv")}:
        raise SystemExit("Folds differ from the main v3 run.")
    reference = {r["image_id"]: r for r in read_csv(v3_run / "per_image.csv")}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    meta_out = args.run_dir / "run_metadata.json"
    fingerprint = {"config_sha256": sha256_file(args.config), "v3_config_sha256": sha256_file(v3_path),
                   "metadata_sha256": sha256_file(meta_path), "registry_sha256": sha256_file(reg_path), "steps": steps}
    if meta_out.is_file():
        meta = json.loads(meta_out.read_text(encoding="utf-8"))
        if any(meta.get(key) != value for key, value in fingerprint.items()):
            raise SystemExit("Config, data or steps changed since this run directory was started; use a new directory.")
        meta.setdefault("resumed_at_utc", []).append(datetime.now(timezone.utc).isoformat())
    else:
        meta = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": config["protocol"], "official_run": official,
                "command": [sys.executable, *sys.argv], **fingerprint, "device": str(device), "torch": torch.__version__,
                "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    meta["status"] = "running"

    def save_meta() -> None:
        meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_meta()
    tensors = {i: to_unit_tensor(load_view(Path(metadata[i]["image_path"]), "roi", roi), size) for i in ids}

    wanted = list(range(k)) if args.only_runs is None else args.only_runs
    for r in wanted:
        if r in finished_runs(args.run_dir, k):
            print(f"run {r}: already finished, skipped", flush=True)
            continue
        test_f, cal_f, model_fs = run_roles(r, k)
        in_folds = lambda folds: [i for i in ids if fold_of[metadata[i]["sample_id"]] in folds]  # noqa: E731
        model_ids = [i for i in in_folds(model_fs) if metadata[i]["label"] == "OK"]
        model_colours = {colour_of[i] for i in model_ids}
        cal_ids = [i for i in in_folds([cal_f]) if metadata[i]["label"] == "OK"
                   and metadata[i]["capture_session"] != S06 and colour_of[i] in model_colours]
        test_ids = in_folds([test_f])
        if not cal_ids:
            raise SystemExit(f"Run {r}: empty calibration set")
        set_seed(params["seed"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(f"run {r}: training on {len(model_ids)} images, calibration {len(cal_ids)}, test {len(test_ids)}", flush=True)
        model, train_seconds, quantiles = train_efficientad(
            params, steps, [tensors[i] for i in model_ids], [tensors[i] for i in cal_ids], size, device,
            args.run_dir / f"run{r}_training_log.csv")
        torch.save(model.state_dict(), args.run_dir / f"run{r}_efficientad.pt")
        cal_scores, _, _ = score(model, [tensors[i] for i in cal_ids], device)
        test_scores, test_maps, test_seconds = score(model, [tensors[i] for i in test_ids], device)
        np.savez_compressed(args.run_dir / f"run{r}_outputs.npz", cal_ids=np.asarray(cal_ids), test_ids=np.asarray(test_ids),
                            cal_scores=cal_scores, test_scores=test_scores, test_maps=test_maps.astype(np.float16))
        done = {"run": r, "test_fold": test_f, "calibration_fold": cal_f, "model_folds": " ".join(map(str, model_fs)),
                "model_images": len(model_ids), "calibration_images": len(cal_ids), "test_images": len(test_ids),
                "model_colours": " ".join(sorted(model_colours)),
                "threshold_F": float(upper_empirical_quantile(cal_scores, q)),
                "threshold_F_q2": float(upper_empirical_quantile(cal_scores, q2)),
                "train_seconds": train_seconds, "map_quantiles": json.dumps(quantiles),
                "inference_ms_p50": float(np.percentile(test_seconds, 50) * 1000),
                "inference_ms_p95": float(np.percentile(test_seconds, 95) * 1000),
                "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None,
                "finished_at_utc": datetime.now(timezone.utc).isoformat()}
        (args.run_dir / f"run{r}_done.json").write_text(json.dumps(done, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"run {r}: thresholds q95 {done['threshold_F']:.4f} q90 {done['threshold_F_q2']:.4f}, {train_seconds:.0f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if finished_runs(args.run_dir, k) != list(range(k)):
        meta["status"] = "partial"
        save_meta()
        print("Not all runs are finished; evaluation skipped.")
        return
    run_rows = [json.loads((args.run_dir / f"run{r}_done.json").read_text(encoding="utf-8")) for r in range(k)]
    write_rows(args.run_dir / "runs.csv", run_rows)
    records: dict[str, dict[str, Any]] = {}
    for row in run_rows:
        saved = np.load(args.run_dir / f"run{row['run']}_outputs.npz")
        colours_in_model = set(row["model_colours"].split())
        for i, value in zip(saved["test_ids"].tolist(), saved["test_scores"].tolist()):
            records[i] = {"run": row["run"], "enrolled": colour_of[i] in colours_in_model, "score": float(value),
                          "thr": row["threshold_F"], "thr2": row["threshold_F_q2"]}
    if sorted(records) != ids:
        raise SystemExit("Test folds do not cover every image exactly once.")
    meta["status"] = "thresholds_frozen"
    save_meta()

    # ------------------------------------------------------------------ evaluation (labels read here)
    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    sessions = np.asarray([metadata[i]["capture_session"][-3:] for i in ids])
    colours = np.asarray([colour_of[i] for i in ids])
    runs = np.asarray([records[i]["run"] for i in ids])
    enrolled = np.asarray([records[i]["enrolled"] for i in ids])
    f_score = np.asarray([records[i]["score"] for i in ids])
    thr = np.asarray([records[i]["thr"] for i in ids])
    thr2 = np.asarray([records[i]["thr2"] for i in ids])
    margin = f_score - thr
    other = {v: np.asarray([float(reference[i][f"score_{v}"]) for i in ids]) for v in "DE"}
    alerts = {"q95": (f_score > thr).astype(np.uint8), "q90": (f_score > thr2).astype(np.uint8)}
    write_rows(args.run_dir / "per_image.csv", [
        {"image_id": i, "sample_id": groups[n], "session": sessions[n], "colour": colours[n], "label": "NG" if labels[n] else "OK",
         "run": int(runs[n]), "enrolled": bool(enrolled[n]), "score_F": f_score[n], "threshold_F": thr[n], "margin": margin[n],
         "alert_F": int(alerts["q95"][n]), "threshold_F_q2": thr2[n], "alert_F_q2": int(alerts["q90"][n])} for n, i in enumerate(ids)])

    def boot(mask: np.ndarray, statistic) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return cluster_bootstrap(groups[idx], lambda sub: statistic(idx[sub]), ci["resamples"], ci["level"], ci["seed"])

    def op(mask: np.ndarray, name: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)

        def stat(j: np.ndarray) -> dict[str, float]:
            out = operating(labels[j], alerts[name][j])
            if not (np.isfinite(out["recall"]) and np.isfinite(out["fpr"])):
                raise ValueError("one class")
            return {"recall": out["recall"], "fpr": out["fpr"]}

        return {**operating(labels[idx], alerts[name][idx]), "ci": boot(mask, stat)["intervals"]}

    def ranking(mask: np.ndarray) -> dict[str, Any]:
        def stat(j: np.ndarray) -> dict[str, float]:
            return {**image_metrics(labels[j], f_score[j], None), "margin_auroc": auroc(labels[j], margin[j])}

        return {**stat(np.flatnonzero(mask)), "ci": boot(mask, stat)["intervals"]}

    def paired(mask: np.ndarray, variant: str) -> dict[str, Any]:
        def stat(j: np.ndarray) -> dict[str, float]:
            a, b = image_metrics(labels[j], f_score[j], None), image_metrics(labels[j], other[variant][j], None)
            return {key: a[key] - b[key] for key in a}

        return {**stat(np.flatnonzero(mask)), "ci": boot(mask, stat)["intervals"]}

    summary: dict[str, Any] = {"counts": {}, "operating": {}, "ranking": {}, "paired": {}, "per_run_auroc_enrolled": {}}
    for name, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), dtype=bool))):
        summary["counts"][name] = {"ok": int(((labels == 0) & mask).sum()), "ng": int(((labels == 1) & mask).sum()),
                                   "samples": int(np.unique(groups[mask]).size)}
        summary["operating"][name] = {"q95": op(mask, "q95"), "q90": op(mask, "q90")}
        summary["ranking"][name] = ranking(mask)
        summary["paired"][name] = {"F-D": paired(mask, "D"), "F-E": paired(mask, "E")}
    for r in range(k):
        m = enrolled & (runs == r)
        summary["per_run_auroc_enrolled"][r] = auroc(labels[m], f_score[m])
    session_rows = []
    for session in sorted(set(sessions)):
        m = (sessions == session) & enrolled
        o = operating(labels[m], alerts["q95"][m])
        session_rows.append({"session": session, "enrolled_ok": int((labels[m] == 0).sum()), "enrolled_ng": int(labels[m].sum()),
                             "F_tp": o["tp"], "F_fp": o["fp"]})
    write_rows(args.run_dir / "per_session.csv", session_rows)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                 "train_seconds_total": float(sum(row["train_seconds"] for row in run_rows))})
    save_meta()
    print(json.dumps({"counts": summary["counts"], "operating": summary["operating"], "ranking": summary["ranking"],
                      "paired": summary["paired"]}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
