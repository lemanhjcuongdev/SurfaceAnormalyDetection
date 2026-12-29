"""Freeze labels and score the S10 session once with the preregistered prototype (D-215).

The two stages are deliberately separate: freeze writes and hashes labels before any
S10 model prediction; score refuses to start a second time, including after a failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/metadata/INTERNAL_IMAGE_REGISTRY.xlsx"
FROZEN = ROOT / "runs/deployment_freeze_20261203/frozen_config.json"
MODEL = ROOT / "runs/prototype/20261126-model01"
ARCHIVE = ROOT / "artifacts/archive_v1.1_20261130"
WORKSPACE = Path("D:/CUONG/OneDrive - ptit.edu.vn/PTIT/HK4")
WEIGHTS = Path("C:/Users/cuong/.cache/huggingface/hub/models--timm--wide_resnet50_2.racm_in1k/snapshots/30f73aceaaa1911830a9795b83ab1908dba18719/model.safetensors")
ARCHIVED_WEIGHTS = ARCHIVE / "models/pretrained_backbones/models--timm--wide_resnet50_2.racm_in1k/model.safetensors"
EXPECTED_CONFIG = "3c49a0a2eafe51cf9660269746017f55f056eced242b2add86e1655e314a0006"
EXPECTED_WEIGHTS = "03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000"
EXTRA_CODE = ["scripts/explore_cv_v3_variants.py", "src/iad_w1/manifest_data.py", "src/iad_w1/normal_calibration.py"]
PACKAGES = ["torch", "torchvision", "anomalib", "numpy", "pillow", "timm", "huggingface-hub", "safetensors"]
FIELDS = ["image_id", "sample_id", "file_name", "source_folder", "label", "color_finish", "material",
          "geometry_class", "capture_qc_status", "image_sha256"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def verify_configuration() -> tuple[dict, dict]:
    if sha256(FROZEN) != EXPECTED_CONFIG:
        raise ValueError("The frozen deployment configuration has changed")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    for relative, expected in frozen["files_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Frozen model or code has changed: {relative}")
    extra = {}
    for relative in EXTRA_CODE:
        current = sha256(ROOT / relative)
        if current != sha256(ARCHIVE / "code/working_tree" / relative):
            raise ValueError(f"Scoring dependency differs from archived source: {relative}")
        extra[relative] = current
    if sha256(WEIGHTS) != EXPECTED_WEIGHTS or sha256(ARCHIVED_WEIGHTS) != EXPECTED_WEIGHTS:
        raise ValueError("Pretrained backbone weights differ from the archived copy")
    ref = WEIGHTS.parents[2] / "refs/main"
    if ref.read_text(encoding="utf-8").strip() != WEIGHTS.parent.name:
        raise ValueError("The active pretrained-backbone cache revision has changed")
    description = json.loads((MODEL / "model.json").read_text(encoding="utf-8"))
    for key in ("model_id", "input_size", "aggregation", "roi", "thresholds", "registered_colours"):
        if description[key] != frozen[key]:
            raise ValueError(f"Prototype description differs from frozen configuration: {key}")
    return frozen, extra


def verify_environment() -> dict:
    import torch

    expected = {}
    for line in (ARCHIVE / "environment/pip_freeze.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            expected[name.lower().replace("_", "-")] = version
    actual = {name: importlib.metadata.version(name) for name in PACKAGES}
    for name, version in actual.items():
        if expected.get(name.lower().replace("_", "-")) != version:
            raise ValueError(f"Package version differs from archived environment: {name}")
    if not torch.cuda.is_available():
        raise ValueError("The original CUDA device is unavailable; no CPU substitution is allowed")
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=15, check=False)
        gpu_info = smi.stdout.strip() if smi.returncode == 0 else "unavailable"
    except (OSError, subprocess.SubprocessError):
        gpu_info = "unavailable"
    all_packages = sorted({f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()
                           if dist.metadata.get("Name")})
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "processor": platform.processor(), "device": torch.cuda.get_device_name(0),
            "nvidia_smi": gpu_info, "versions_checked": actual, "all_packages": all_packages}


def collect_labels(expected_registry_sha: str) -> list[dict[str, str]]:
    import openpyxl
    from PIL import Image, ImageOps

    if sha256(REGISTRY) != expected_registry_sha:
        raise ValueError("Registry changed since the labels were inspected")
    workbook = openpyxl.load_workbook(REGISTRY, read_only=True, data_only=True)
    sheet = workbook["Anh_cho_xac_nhan"]
    headers = [cell.value for cell in next(sheet.rows)]
    rows = []
    for values in sheet.iter_rows(min_row=2, values_only=True):
        if not values[0] or not str(values[0]).startswith("S10-"):
            continue
        row = dict(zip(headers, values))
        item = {key: str(row.get(key) or "") for key in FIELDS if key != "image_sha256"}
        item["image_sha256"] = str(row.get("sha256") or "")
        if item["label"] not in {"OK", "NG"}:
            raise ValueError(f"Missing confirmed label: {item['image_id']}")
        if item["source_folder"] != "RESOURCES/03122026" or Path(item["file_name"]).name != item["file_name"]:
            raise ValueError("Unexpected source location or file name")
        image = WORKSPACE / item["source_folder"] / item["file_name"]
        if sha256(image) != item["image_sha256"]:
            raise ValueError(f"Image bytes differ from registry: {item['image_id']}")
        with Image.open(image) as im:
            if im.size != (3000, 4000):
                raise ValueError(f"Unexpected image size: {item['image_id']}")
            # Decode the complete image now; this does not invoke any model.
            im.load()
            corrected = ImageOps.exif_transpose(im)
            if corrected.size[0] < 3000 or corrected.size[1] < 1957:
                raise ValueError(f"Image cannot contain the frozen ROI: {item['image_id']}")
        rows.append(item)
    workbook.close()
    if sha256(REGISTRY) != expected_registry_sha:
        raise ValueError("Registry changed while labels were read")
    rows.sort(key=lambda row: row["image_id"])
    counts = Counter(row["sample_id"] for row in rows)
    expected = {f"M{i:02d}": 2 if i == 38 else 3 for i in range(38, 47)}
    if len(rows) != 26 or len({row["image_id"] for row in rows}) != 26 or counts != expected:
        raise ValueError("S10 image or specimen mapping differs from the confirmed inventory")
    if len({row["image_sha256"] for row in rows}) != 26:
        raise ValueError("Duplicate S10 image bytes")
    return rows


def freeze(out: Path, expected_registry_sha: str) -> None:
    frozen, extra = verify_configuration()
    environment = verify_environment()
    rows = collect_labels(expected_registry_sha)
    if any(row["color_finish"] not in frozen["registered_colours"] for row in rows):
        raise ValueError("At least one colour is outside the frozen registered groups")
    out.mkdir(parents=True, exist_ok=False)
    labels = out / "frozen_labels.csv"
    with labels.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    write_json(out / "environment.json", environment)
    write_json(out / "frozen_config_snapshot.json", frozen)
    lock = {
        "locked_at_utc": utcnow(), "purpose": "S10 single-pass evaluation, D-215 and D-222",
        "registry_sha256": expected_registry_sha, "labels_sha256": sha256(labels),
        "config_sha256": sha256(FROZEN), "script_sha256": sha256(Path(__file__)),
        "backbone_sha256": EXPECTED_WEIGHTS, "extra_code_sha256": extra,
        "images": len(rows), "specimens": len({row['sample_id'] for row in rows}),
        "labels": dict(Counter(row["label"] for row in rows)), "seed": 42,
        "source_image_root": str(WORKSPACE), "device_required": "cuda",
        "label_attestation": "Researcher confirmed S10 was not model-scored before labelling; four AI visual suggestions were available.",
        "capture_qc": "Camera settings reported by researcher; EXIF fields unavailable.",
        "freeze_command": [sys.executable, *sys.argv],
    }
    write_json(out / "freeze.json", lock)
    print(json.dumps({"stage": "frozen", "locked_at_utc": lock["locked_at_utc"],
                      "labels_sha256": lock["labels_sha256"], "images": len(rows), "labels": lock["labels"]}))


def counts(rows: list[dict], threshold_key: str) -> dict:
    c = Counter()
    registered = [row for row in rows if row["registered"]]
    for row in registered:
        alert = bool(row[threshold_key])
        c[("TP" if alert else "FN") if row["label"] == "NG" else ("FP" if alert else "TN")] += 1
    result = {key: c[key] for key in ("TP", "FP", "FN", "TN")}
    result["NG_images"] = result["TP"] + result["FN"]
    result["OK_images"] = result["FP"] + result["TN"]
    result["NG_specimens_detected"] = len({row["sample_id"] for row in registered
                                            if row["label"] == "NG" and row[threshold_key]})
    result["NG_specimens"] = len({row["sample_id"] for row in registered if row["label"] == "NG"})
    return result


def perform_once(out: Path, rows: list[dict], root: Path, scorer, decide, config: dict) -> list[dict]:
    import numpy as np

    marker = out / "score_started.json"
    write_json(marker, {"started_at_utc": utcnow(), "planned_images": len(rows), "model_id": config["model_id"]})
    (out / "grids").mkdir(exist_ok=False)
    results = []
    registered = set(config["registered_colours"])
    q90, q95 = config["thresholds"]["q90"], config["thresholds"]["q95"]
    for row in rows:
        image = root / row["source_folder"] / row["file_name"]
        try:
            body = image.read_bytes()
            if hashlib.sha256(body).hexdigest() != row["image_sha256"]:
                raise ValueError("Image bytes changed after label freeze")
            append_jsonl(out / "attempts.jsonl", {"event": "started", "image_id": row["image_id"], "at_utc": utcnow()})
            result = scorer(body)  # Exactly one model call for this image.
            score = float(result["score"])
            if not math.isfinite(score):
                raise ValueError("Non-finite model score")
            grid = out / "grids" / f"{row['image_id']}.npz"
            np.savez_compressed(grid, grid=np.asarray(result["grid"], dtype=np.float32))
            item = {"image_id": row["image_id"], "sample_id": row["sample_id"], "label": row["label"],
                    "colour": row["color_finish"], "image_sha256": row["image_sha256"],
                    "registered": row["color_finish"] in registered, "score": score,
                    "q90": q90, "q95": q95, "alert_q90": score > q90, "alert_q95": score > q95,
                    "decision": decide(score, q90, q95, row["color_finish"], registered),
                    "timings": result.get("timings", {}), "grid_sha256": sha256(grid)}
            append_jsonl(out / "per_image.jsonl", item)
            append_jsonl(out / "attempts.jsonl", {"event": "completed", "image_id": row["image_id"], "at_utc": utcnow()})
            results.append(item)
        except BaseException as exc:
            append_jsonl(out / "attempts.jsonl", {"event": "failed", "image_id": row["image_id"],
                                                   "at_utc": utcnow(), "error": repr(exc)})
            raise
    return results


def score(out: Path) -> None:
    lock = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    if (out / "score_started.json").exists():
        raise RuntimeError("S10 scoring has already started; automatic retry is forbidden")
    if sha256(out / "frozen_labels.csv") != lock["labels_sha256"] or sha256(REGISTRY) != lock["registry_sha256"]:
        raise ValueError("Frozen labels or source registry changed after the lock")
    if sha256(Path(__file__)) != lock["script_sha256"]:
        raise ValueError("Scoring script changed after the lock")
    frozen, extra = verify_configuration()
    if extra != lock["extra_code_sha256"]:
        raise ValueError("Scoring dependencies changed after the lock")
    verify_environment()
    with (out / "frozen_labels.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != lock["images"] or len({row["image_id"] for row in rows}) != lock["images"]:
        raise ValueError("The frozen image manifest is inconsistent")
    if datetime.fromisoformat(lock["locked_at_utc"]) <= datetime.fromisoformat(frozen["frozen_at_utc"]):
        raise ValueError("The label lock must be later than the deployment configuration")
    for row in rows:
        image = WORKSPACE / row["source_folder"] / row["file_name"]
        if sha256(image) != row["image_sha256"]:
            raise ValueError(f"Image changed after the label lock: {row['image_id']}")
    # Do not permit any network access for pretrained weights.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    import torch
    from prototype_core import decide
    from serve_prototype import load_scorer

    torch.manual_seed(lock["seed"])
    torch.cuda.manual_seed_all(lock["seed"])
    description = json.loads((MODEL / "model.json").read_text(encoding="utf-8"))
    scorer, device = load_scorer(MODEL, description, "cuda")
    if device != "cuda":
        raise RuntimeError("The frozen model did not load on CUDA")
    results = perform_once(out, rows, WORKSPACE, scorer, decide, frozen)
    summary = {
        "completed_at_utc": utcnow(), "model_id": frozen["model_id"], "device": device,
        "frozen_labels_sha256": lock["labels_sha256"], "config_sha256": lock["config_sha256"],
        "images": len(results), "specimens": len({row["sample_id"] for row in results}),
        "unregistered_images": sum(not row["registered"] for row in results),
        "q95": counts(results, "alert_q95"), "q90": counts(results, "alert_q90"),
        "decisions": dict(Counter(row["decision"] for row in results)),
        "score_command": [sys.executable, *sys.argv],
        "limitations": "Descriptive counts only; few specimens, no confidence interval or complete independent validation.",
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["freeze", "score"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--expected-registry-sha", default=None)
    args = parser.parse_args()
    if args.stage == "freeze":
        if not args.expected_registry_sha:
            parser.error("freeze requires --expected-registry-sha")
        freeze(args.out_dir, args.expected_registry_sha.lower())
    else:
        score(args.out_dir)


if __name__ == "__main__":
    main()
