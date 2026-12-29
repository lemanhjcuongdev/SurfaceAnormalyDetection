"""Replay the run-0 test fold of protocol v5 through the prototype's HTTP API (D-169).

Reproduction gate: scores must match the saved v5 run (relative deviation <= 0.1%) and every q95 decision must be
identical. Latency is measured after warm-up requests; numbers are descriptive only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np

from prototype_core import percentile

RUN = 0


def post_image(base: str, path: Path, colour: str, tag: str) -> tuple[dict, float]:
    query = urllib.parse.urlencode({"colour": colour, "operator": "replay", "tag": tag, "file_name": path.name})
    body = path.read_bytes()
    request = urllib.request.Request(f"{base}/api/inspect?{query}", data=body, method="POST",
                                     headers={"Content-Type": "image/jpeg"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload, (time.perf_counter() - started) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--v5-run", type=Path, default=ROOT / "runs" / "internal_cv_v5" / "20261114-run01")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "manifests" / "internal_v2" / "metadata.csv")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-relative-deviation", type=float, default=1e-3,
                        help="Score gate against the v5 run; 1e-2 for CPU as in D-129/D-173.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    metadata = {r["image_id"]: r for r in csv.DictReader(args.metadata.open(encoding="utf-8"))}
    rows = [r for r in csv.DictReader((args.v5_run / "per_image.csv").open(encoding="utf-8")) if int(r["run"]) == RUN]
    saved = np.load(args.v5_run / f"run{RUN}_scores.npz")
    model = json.loads(urllib.request.urlopen(f"{args.base_url}/api/model", timeout=30).read().decode("utf-8"))
    aggregation = model["aggregation"]
    assert all(r["input_size"] == "R512" and r["aggregation"] == aggregation for r in rows), "run 0 setting differs from the served model"
    reference = dict(zip(list(saved["test_ids"]), np.asarray(saved[f"R512_{aggregation}_test"], dtype=np.float64)))
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True)

    for r in rows[: args.warmup]:
        post_image(args.base_url, Path(metadata[r["image_id"]]["image_path"]), r["colour"], "warmup")

    out, errors = [], 0
    for r in rows:
        image_id = r["image_id"]
        try:
            payload, client_ms = post_image(args.base_url, Path(metadata[image_id]["image_path"]), r["colour"], "replay")
        except (urllib.error.URLError, OSError) as exc:
            errors += 1
            print(f"request failed for {image_id}: {exc}")
            continue
        ref = float(reference[image_id])
        alert = int(payload["score"] > payload["q95"])
        out.append({
            "image_id": image_id, "label": r["label"], "colour": r["colour"], "enrolled": r["enrolled"],
            "inspection_id": payload["id"], "score": payload["score"], "v5_score": ref,
            "relative_deviation": abs(payload["score"] - ref) / abs(ref), "decision": payload["decision"],
            "alert_q95": alert, "v5_alert": int(r["alert"]), "registered": int(payload["registered"]),
            "client_roundtrip_ms": client_ms, **{k: v for k, v in payload["timings"].items()},
        })
    with (args.out_dir / "replay.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)

    enrolled = [o for o in out if o["enrolled"] == "True"]
    count = lambda rows_, label, key, value: sum(1 for o in rows_ if o["label"] == label and o[key] == value)  # noqa: E731
    stages = ["decode_preprocess_ms", "inference_ms", "render_save_ms", "server_total_with_log_ms", "client_roundtrip_ms"]
    summary = {
        "protocol": "D-169", "model_id": model["model_id"], "thresholds": model["thresholds"], "device": model.get("device"),
        "max_relative_deviation_allowed": args.max_relative_deviation, "images": len(out), "request_errors": errors, "warmup_requests": args.warmup,
        "max_relative_deviation": max(o["relative_deviation"] for o in out),
        "decisions_identical_to_v5": all(o["alert_q95"] == o["v5_alert"] for o in out),
        "registered_matches_enrolled": all(bool(o["registered"]) == (o["enrolled"] == "True") for o in out),
        "enrolled": {"ok": sum(1 for o in enrolled if o["label"] == "OK"), "ng": sum(1 for o in enrolled if o["label"] == "NG"),
                     "ng_alert": count(enrolled, "NG", "decision", "alert"), "ng_review": count(enrolled, "NG", "decision", "review"),
                     "ok_alert": count(enrolled, "OK", "decision", "alert"), "ok_review": count(enrolled, "OK", "decision", "review")},
        "not_enrolled": {"images": len(out) - len(enrolled), "manual": sum(1 for o in out if o["decision"] == "manual")},
        "latency_ms": {s: {"p50": percentile([o[s] for o in out], 50), "p95": percentile([o[s] for o in out], 95)} for s in stages},
    }
    summary["gate"] = bool(errors == 0 and summary["max_relative_deviation"] <= args.max_relative_deviation and summary["decisions_identical_to_v5"]
                           and summary["registered_matches_enrolled"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["gate"]:
        raise SystemExit("Reproduction gate failed.")


if __name__ == "__main__":
    main()
