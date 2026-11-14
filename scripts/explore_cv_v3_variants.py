"""Exploratory PatchCore variants on the v3 folds (protocol D-154): resolution, layers, memory bank, greyscale.

Folds, run roles and the calibration rule are those of D-151, read from the main v3 run. The anomalib
PatchCore model is used as is, but patch embeddings of the model images are stacked on the CPU; only
the projected features of the coreset search and the final memory bank live on the GPU, so inputs
above 256 x 256 fit a 4 GB card. With the default arguments the script repeats the main run step by
step (same seed and random draws) and reports how closely the D scores are reproduced.

Exploratory only: these numbers show which changes look promising. They are not the main result and
select nothing for it.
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

def greedy_coreset(features, n_select: int, first: int, fast: bool = False) -> list[int]:
    """k-center greedy on projected features (torch tensor), as anomalib's KCenterGreedy.select_coreset_idxs.

    `fast` computes the same distances from squared norms and one matrix-vector product, without the
    full-size temporary; used for large inputs. Results can differ from the reference formula only by
    floating-point rounding.
    """
    import torch

    selected = [int(first)]
    idx = torch.as_tensor(first, device=features.device)
    min_distances = None
    squared = (features * features).sum(dim=1, keepdim=True) if fast else None
    for _ in range(n_select - 1):
        centre = features[idx].squeeze()
        if fast:
            distances = (squared - 2.0 * (features @ centre).unsqueeze(1) + (centre * centre).sum()).clamp_min_(0).sqrt_()
        else:
            distances = torch.linalg.norm(features - centre, ord=2, dim=1, keepdim=True)
        min_distances = distances if min_distances is None else torch.minimum(min_distances, distances)
        _, idx = torch.max(min_distances.squeeze(1), dim=0)
        min_distances.scatter_(0, idx.unsqueeze(0).unsqueeze(1), 0.0)
        selected.append(int(idx.item()))
    return selected


def recall_at_fpr(ok_scores: np.ndarray, ng_scores: np.ndarray, fpr: float) -> tuple[int, int]:
    """(NG above, OK above) for the lowest threshold that keeps at most `fpr` of the OK scores above it."""
    ok = np.sort(np.asarray(ok_scores, dtype=np.float64))
    allowed = int(np.floor(fpr * ok.size))
    threshold = ok[ok.size - allowed - 1] if allowed < ok.size else -np.inf
    return int(np.sum(np.asarray(ng_scores) > threshold)), int(np.sum(ok > threshold))


# --------------------------------------------------------------------------- model steps

def build_memory_bank(model, tensors: list, ratio: float, device) -> dict[str, Any]:
    """Fill model.memory_bank from model images; embeddings stay on the CPU until the coreset is chosen."""
    import torch
    from anomalib.models.components.dimensionality_reduction import SparseRandomProjection

    model.train()
    parts = []
    with torch.no_grad():
        for tensor in tensors:
            model(tensor.unsqueeze(0).to(device))          # training forward appends to embedding_store
            parts.append(model.embedding_store.pop().cpu())
    embedding = torch.vstack(parts)
    del parts
    n = embedding.shape[0]
    if ratio >= 1.0:
        bank = embedding
    else:
        projector = SparseRandomProjection(eps=0.9)
        projector.fit(embedding)                            # shape and random matrix only
        matrix = projector.sparse_random_matrix.to(device)
        features = torch.cat([chunk.to(device) @ matrix.T.type(chunk.dtype) for chunk in embedding.split(32768)])
        first = torch.randint(high=n, size=(1,), device=features.device).squeeze()
        indices = greedy_coreset(features, int(n * ratio), int(first.item()), fast=n > 250_000)
        del features, matrix
        bank = embedding[torch.as_tensor(indices)]
    model.memory_bank = bank.to(device)
    info = {"patches": int(n), "memory_bank": list(model.memory_bank.shape)}
    del embedding
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return info


def score_image(model, tensor, device) -> tuple[float, float, np.ndarray]:
    """(PatchCore image score, D score = max of smoothed map, patch-score grid) for one image."""
    import torch

    model.eval()
    with torch.inference_mode():
        x = tensor.unsqueeze(0).to(device).type(model.memory_bank.dtype)
        features = model.feature_extractor(x)
        features = {layer: model.feature_pooler(feature) for layer, feature in features.items()}
        embedding = model.generate_embedding(features)
        _, _, grid_h, grid_w = embedding.shape
        flat = model.reshape_embedding(embedding)
        patch_scores, locations = model.nearest_neighbors(embedding=flat, n_neighbors=1)
        pred = model.compute_anomaly_score(patch_scores.reshape(1, -1), locations.reshape(1, -1), flat)
        amap = model.anomaly_map_generator(patch_scores.reshape(1, 1, grid_h, grid_w), x.shape[-2:])
        grid = patch_scores.reshape(grid_h, grid_w).cpu().numpy().astype(np.float32)
        amap = amap.squeeze().cpu().numpy().astype(np.float32)
    return float(pred.reshape(-1)[0].item()), float(smooth_map_3x3(amap).max()), grid


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v3.yaml")
    parser.add_argument("--cv-run", type=Path, default=ROOT / "runs" / "internal_cv_v3" / "20261113-run01")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--input-size", type=int, nargs=2, metavar=("H", "W"), default=[256, 256])
    parser.add_argument("--layers", nargs="+", default=None)
    parser.add_argument("--coreset-ratio", type=float, default=None)
    parser.add_argument("--greyscale", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    from run_internal_cv_v3 import S06, assign_colour_folds, operating, primary_colours, run_roles
    from run_internal_experiment import cluster_bootstrap, image_metrics, load_view, read_csv, sha256_file, to_tensor, write_rows
    from run_internal_failure_analysis import registry_rows
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / config["base_config"]).read_text(encoding="utf-8"))
    k, seed, q, ci = config["folds"]["k"], config["seed"], config["threshold_rule"]["quantile"], config["confidence_interval"]
    unknown = config["unknown_colour"]
    params = base["patchcore"]
    layers = args.layers or params["layers"]
    ratio = params["coreset_sampling_ratio"] if args.coreset_ratio is None else args.coreset_ratio
    size, roi = tuple(args.input_size), base["variants"]["B"]["roi"]
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")

    metadata = {r["image_id"]: r for r in read_csv(ROOT / config["metadata"])}
    registry = registry_rows(ROOT / config["registry"])
    reference = {r["image_id"]: r for r in read_csv(args.cv_run / "per_image.csv")}
    ids = sorted(metadata)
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
    if fold_of != {r["sample_id"]: int(r["fold"]) for r in read_csv(args.cv_run / "folds.csv")}:
        raise SystemExit("Folds differ from the main v3 run.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True)
    meta: dict[str, Any] = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": "D-154 (exploratory)",
        "tag": args.tag, "input_size": list(size), "layers": layers, "coreset_ratio": ratio, "greyscale": args.greyscale,
        "cv_run": str(args.cv_run), "reference_sha256": sha256_file(args.cv_run / "per_image.csv"),
        "command": [sys.executable, *sys.argv], "device": str(device),
    }
    meta_path = args.out_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def view(image_id: str):
        image = load_view(Path(metadata[image_id]["image_path"]), "roi", roi)
        if args.greyscale:
            image = image.convert("L").convert("RGB")
        return to_tensor(image, size)

    tensors = {i: view(i) for i in ids}
    records: dict[str, dict[str, Any]] = {}
    grids: dict[str, np.ndarray] = {}
    run_rows = []
    for r in range(k):
        test_f, cal_f, model_fs = run_roles(r, k)
        in_folds = lambda folds: [i for i in ids if fold_of[metadata[i]["sample_id"]] in folds]  # noqa: E731
        model_ids = [i for i in in_folds(model_fs) if metadata[i]["label"] == "OK"]
        model_colours = {colour_of[i] for i in model_ids}
        cal_ids = [i for i in in_folds([cal_f]) if metadata[i]["label"] == "OK"
                   and metadata[i]["capture_session"] != S06 and colour_of[i] in model_colours]
        test_ids = in_folds([test_f])
        set_seed(seed)
        model = PatchcoreModel(backbone=params["backbone"], layers=layers, pre_trained=True,
                               num_neighbors=params["num_neighbors"]).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = datetime.now(timezone.utc)
        info = build_memory_bank(model, [tensors[i] for i in model_ids], ratio, device)
        cal = [score_image(model, tensors[i], device) for i in cal_ids]
        thr_c = upper_empirical_quantile(np.asarray([c[0] for c in cal]), q)
        thr_d = upper_empirical_quantile(np.asarray([c[1] for c in cal]), q)
        for i in test_ids:
            pred, d, grid = score_image(model, tensors[i], device)
            records[i] = {"run": r, "enrolled": colour_of[i] in model_colours, "pred": pred, "D": d, "thr_C": thr_c, "thr_D": thr_d}
            grids[i] = grid.astype(np.float16)
        run_rows.append({"run": r, "model_images": len(model_ids), "calibration_images": len(cal_ids), "test_images": len(test_ids),
                         **info, "threshold_C": thr_c, "threshold_D": thr_d,
                         "seconds": (datetime.now(timezone.utc) - started).total_seconds(),
                         "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None})
        print(f"[{args.tag}] run {r}: bank {info['memory_bank']}, thr D {thr_d:.2f}, {run_rows[-1]['seconds']:.0f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_rows(args.out_dir / "runs.csv", run_rows)
    np.savez_compressed(args.out_dir / "patch_grids.npz", **grids)

    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    sessions = np.asarray([metadata[i]["capture_session"][-3:] for i in ids])
    runs = np.asarray([records[i]["run"] for i in ids])
    enrolled = np.asarray([records[i]["enrolled"] for i in ids])
    d = np.asarray([records[i]["D"] for i in ids])
    pred = np.asarray([records[i]["pred"] for i in ids])
    alerts = (d > np.asarray([records[i]["thr_D"] for i in ids])).astype(np.uint8)
    ref_d = np.asarray([float(reference[i]["score_D"]) for i in ids])
    write_rows(args.out_dir / "per_image.csv", [
        {"image_id": i, "sample_id": groups[n], "session": sessions[n], "colour": colour_of[i], "label": "NG" if labels[n] else "OK",
         "run": int(runs[n]), "enrolled": bool(enrolled[n]), "score_pred": pred[n], "score_D": d[n],
         "threshold_D": records[i]["thr_D"], "alert_D": int(alerts[n])} for n, i in enumerate(ids)])

    def boot(mask: np.ndarray, statistic) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return cluster_bootstrap(groups[idx], lambda sub: statistic(idx[sub]), ci["resamples"], ci["level"], ci["seed"])["intervals"]

    summary: dict[str, Any] = {"tag": args.tag, "reproduction_max_rel_diff_vs_reference_D": float(np.max(np.abs(d - ref_d) / ref_d))}
    for name, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), dtype=bool))):
        idx = np.flatnonzero(mask)
        rank = image_metrics(labels[idx], d[idx], None)
        point = operating(labels[idx], alerts[idx])

        def op_stat(j: np.ndarray) -> dict[str, float]:
            out = operating(labels[j], alerts[j])
            if not (np.isfinite(out["recall"]) and np.isfinite(out["fpr"])):
                raise ValueError("one class")
            return {"recall": out["recall"], "fpr": out["fpr"]}

        def diff(j: np.ndarray) -> dict[str, float]:
            return {"auroc": image_metrics(labels[j], d[j], None)["image_auroc"] - image_metrics(labels[j], ref_d[j], None)["image_auroc"]}

        oracle = {}
        for fpr in (0.05, 0.10, 0.20):
            tp = fp = 0
            for r in range(k):
                m = mask & (runs == r)
                if (labels[m] == 0).any():
                    a, b = recall_at_fpr(d[m & (labels == 0)], d[m & (labels == 1)], fpr)
                    tp, fp = tp + a, fp + b
            oracle[f"fpr_{fpr:.2f}"] = {"tp": tp, "fp": fp}
        summary[name] = {
            "ok": int((labels[idx] == 0).sum()), "ng": int(labels[idx].sum()),
            "image_auroc": rank["image_auroc"], "image_auprc": rank["image_auprc"],
            "auroc_ci": boot(mask, lambda j: {"a": image_metrics(labels[j], d[j], None)["image_auroc"]})["a"],
            "auroc_pred_score": image_metrics(labels[idx], pred[idx], None)["image_auroc"],
            "operating_D": {**point, "ci": boot(mask, op_stat)},
            "oracle_recall_within_run": oracle,
            "auroc_minus_reference": {"point": diff(idx)["auroc"], "ci": boot(mask, diff)["auroc"]},
        }
    summary["per_session_auroc_all"] = {
        s: image_metrics(labels[sessions == s], d[sessions == s], None)["image_auroc"] for s in sorted(set(sessions))
        if 0 < labels[sessions == s].sum() < (sessions == s).sum()}
    summary["per_session_enrolled_tp"] = {
        s: f"{int(alerts[(sessions == s) & enrolled & (labels == 1)].sum())}/{int(((sessions == s) & enrolled & (labels == 1)).sum())}"
        for s in sorted(set(sessions))}
    summary["thresholds_D"] = [row["threshold_D"] for row in run_rows]
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    e = summary["enrolled"]
    print(f"[{args.tag}] enrolled AUROC {e['image_auroc']:.3f} {e['auroc_ci']}, TP {e['operating_D']['tp']}/{e['ng']}, "
          f"FP {e['operating_D']['fp']}/{e['ok']}, oracle {e['oracle_recall_within_run']}, repro {summary['reproduction_max_rel_diff_vs_reference_D']:.2e}", flush=True)


if __name__ == "__main__":
    main()
