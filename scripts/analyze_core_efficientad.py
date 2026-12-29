"""EfficientAD-S (F) on the core images, with the statistics of protocol D-193.

Reuses the locked functions of `analyze_core_results.py` unchanged (same bootstrap, seed and within-run AUROC):
operating points of F at q95 and q90 (enrolled and all core test images), within-run AUROC of F next to D and E,
paired within-run AUROC F - D and F - E, paired decisions F vs D and F vs the nested q95 result, per session.
Read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_core_results import operating, paired, paired_decisions, ranking, rows_of, table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--abcde", type=Path, required=True)
    ap.add_argument("--nested", type=Path, required=True)
    ap.add_argument("--efficientad", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    f = rows_of(a.efficientad / "per_image.csv")
    by3 = {r["image_id"]: r for r in rows_of(a.abcde / "per_image.csv")}
    by5 = {r["image_id"]: r for r in rows_of(a.nested / "per_image.csv")}
    assert set(by3) == set(by5) == {r["image_id"] for r in f}, "image sets differ"
    for r in f:
        for src in (by3, by5):
            o = src[r["image_id"]]
            assert (o["run"], o["enrolled"], o["label"], o["sample_id"]) == (r["run"], r["enrolled"], r["label"], r["sample_id"]), r["image_id"]
    merged = [{**r, **{k: by3[r["image_id"]][k] for k in ("score_D", "score_E", "alert_D", "alert_E")},
               "score_nested": by5[r["image_id"]]["score"], "alert_nested": by5[r["image_id"]]["alert"]} for r in f]
    e = [r for r in merged if r["enrolled"] == "True"]
    res = {
        "counts": {"enrolled_ok": sum(r["label"] == "OK" for r in e), "enrolled_ng": sum(r["label"] == "NG" for r in e), "all": len(merged)},
        "operating_enrolled": {"F_q95": operating(e, "alert_F"), "F_q90": operating(e, "alert_F_q2")},
        "operating_all": {"F_q95": operating(merged, "alert_F"), "F_q90": operating(merged, "alert_F_q2")},
        "ranking_enrolled": ranking(e, ["score_F", "score_D", "score_E"]),
        "paired_enrolled": paired(e, [("score_F", "score_D"), ("score_F", "score_E")]),
        "paired_decisions_F_vs_D": paired_decisions(e, "alert_F", "alert_D"),
        "paired_decisions_F_vs_nested": paired_decisions(e, "alert_F", "alert_nested"),
        "by_session": table(e, "session", ["alert_F", "alert_F_q2"]),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    main()
