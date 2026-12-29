"""Analyze the preregistered blind-label review from a deidentified response snapshot.

This script never changes the registry, existing predictions, model, or thresholds.
It reports agreement and two explicitly hypothetical label-sensitivity scenarios.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "runs/label_audit_20261202/mapping.csv"
SELECTION = ROOT / "runs/label_audit_20261202/selection.json"
PREDICTIONS = ROOT / "runs/internal_cv_core/20261126-nested01/per_image.csv"
EXPECTED_MAPPING = "e7ac6ca5cf95c94ed898e19c12c2e6eb217262f0426cd2eb51d1ede5a3a604ba"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def agreement(rows: list[dict]) -> dict:
    valid = [row for row in rows if row["reader_label"] in {"OK", "NG"}]
    c = Counter((row["registry_label"], row["reader_label"]) for row in valid)
    n = len(valid)
    if not n:
        raise ValueError("No usable comparisons")
    observed = (c["OK", "OK"] + c["NG", "NG"]) / n
    expected = (
        (c["OK", "OK"] + c["OK", "NG"]) * (c["OK", "OK"] + c["NG", "OK"])
        + (c["NG", "OK"] + c["NG", "NG"]) * (c["OK", "NG"] + c["NG", "NG"])
    ) / n**2
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {
        "valid": n,
        "unusable": len(rows) - n,
        "registry_OK_reader_OK": c["OK", "OK"],
        "registry_OK_reader_NG": c["OK", "NG"],
        "registry_NG_reader_OK": c["NG", "OK"],
        "registry_NG_reader_NG": c["NG", "NG"],
        "agreement": observed,
        "cohen_kappa": kappa,
    }


def operating(rows: list[dict], alert_key: str) -> dict:
    counts = Counter()
    for row in rows:
        label = row["label"]
        if label not in {"OK", "NG"} or row[alert_key] not in {"0", "1"}:
            raise ValueError("Unexpected locked label or alert")
        predicted = row[alert_key] == "1"
        counts[("TP" if predicted else "FN") if label == "NG" else ("FP" if predicted else "TN")] += 1
    result = {key: counts[key] for key in ("TP", "FP", "FN", "TN")}
    result["NG"] = result["TP"] + result["FN"]
    result["OK"] = result["FP"] + result["TN"]
    result["recall"] = result["TP"] / result["NG"] if result["NG"] else None
    result["fpr"] = result["FP"] / result["OK"] if result["OK"] else None
    return result


def analyze(snapshot: dict, mapping: list[dict], predictions: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    index = {row["code"]: row for row in mapping}
    if len(index) != 249 or sum(row["part"] == "A" for row in mapping) != 80:
        raise ValueError("The declared review mapping is incomplete or has duplicate codes")
    answers = [row for row in snapshot["records"] if row.get("kind") == "answer"]
    latest = {}
    for answer in answers:
        key = (answer.get("rater_id"), answer.get("code"))
        if not all(key) or not answer.get("answered_at"):
            raise ValueError("Missing rater, code, or answer time")
        if key not in latest or answer["answered_at"] > latest[key]["answered_at"]:
            latest[key] = answer
    raters = {key[0] for key in latest}
    if len(raters) != 1:
        raise ValueError("This closed snapshot expects exactly one additional reviewer")
    joined = []
    for (_, code), answer in sorted(latest.items()):
        m = index.get(code)
        if not m or m["part"] != answer["part"]:
            raise ValueError("Unknown review code or mismatched section")
        joined.append({
            "rater_id": answer["rater_id"], "experience": answer.get("experience"),
            "code": code, "part": m["part"], "role": m["role"], "image_id": m["image_id"],
            "sample_id": m["sample_id"], "registry_label": m["label_registry"],
            "reader_label": answer["label"], "answered_at": answer["answered_at"],
        })
    part_a = [row for row in joined if row["part"] == "A"]
    if len(part_a) != 80:
        raise ValueError("The reviewer has not answered all 80 mandatory images")
    by_role = {}
    for role in ("relabelled_ng", "ok_control", "missed_ng_s08"):
        group = [row for row in part_a if row["role"] == role]
        by_role[role] = {"n": len(group), "agree": sum(r["registry_label"] == r["reader_label"] for r in group),
                         "unusable": sum(r["reader_label"] not in {"OK", "NG"} for r in group)}
    disputed = {row["image_id"] for row in joined if row["registry_label"] == "NG" and row["reader_label"] == "OK"}
    enrolled = [row for row in predictions if row["enrolled"] == "True"]
    if len(enrolled) != 157 or len({row["image_id"] for row in enrolled}) != 157:
        raise ValueError("Unexpected registered evaluation set")
    affected = sorted(row["image_id"] for row in enrolled if row["image_id"] in disputed)
    scenarios = {
        "original": enrolled,
        "hypothetical_relabel_to_OK": [{**row, "label": "OK"} if row["image_id"] in disputed else row for row in enrolled],
        "hypothetical_exclude": [row for row in enrolled if row["image_id"] not in disputed],
    }
    result_rows = []
    for name, group in scenarios.items():
        for q, key in (("q95", "alert"), ("q90", "alert_q2")):
            result_rows.append({"scenario": name, "threshold": q, **operating(group, key)})
    baseline = {row["threshold"]: row for row in result_rows if row["scenario"] == "original"}
    if [baseline["q95"][k] for k in ("TP", "FP", "FN", "TN")] != [8, 9, 13, 127]:
        raise ValueError("q95 baseline does not reproduce the locked main result")
    if [baseline["q90"][k] for k in ("TP", "FP", "FN", "TN")] != [13, 19, 8, 117]:
        raise ValueError("q90 baseline does not reproduce the locked secondary result")
    return ({
        "reviewers": 1, "reviewer_experience": sorted({str(row["experience"]) for row in joined}),
        "raw_answer_rows": len(answers), "distinct_answers": len(joined),
        "duplicate_answer_rows": len(answers) - len(joined),
        "part_A": agreement(part_a), "part_A_by_role": by_role,
        "part_B_answered": sum(row["part"] == "B" for row in joined),
        "disputed_registry_NG_all_reviewed": len(disputed),
        "disputed_registry_NG_registered": len(affected), "affected_image_ids": affected,
        "interpretation": "One self-described nonexpert reviewer; hypothetical sensitivity uses that reviewer's vote alone.",
        "model_or_threshold_changed": False,
    }, joined, result_rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if digest(MAPPING) != EXPECTED_MAPPING or json.loads(SELECTION.read_text(encoding="utf-8"))["mapping_sha256"] != EXPECTED_MAPPING:
        raise ValueError("The preregistered mapping checksum has changed")
    snapshot = json.loads(args.responses.read_text(encoding="utf-8"))
    summary, audit, sensitivities = analyze(snapshot, load_csv(MAPPING), load_csv(PREDICTIONS))
    summary["inputs_sha256"] = {"responses": digest(args.responses), "mapping": digest(MAPPING),
                                "predictions": digest(PREDICTIONS), "script": digest(Path(__file__))}
    summary["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["python"] = platform.python_version()
    summary["command"] = [sys.executable, *sys.argv]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.out_dir / "label_audit.csv", audit)
    write_csv(args.out_dir / "sensitivity.csv", sensitivities)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"agreement": summary["part_A"], "by_role": summary["part_A_by_role"],
                      "affected_registered": summary["disputed_registry_NG_registered"],
                      "sensitivity": sensitivities}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
