"""Third pass of the manuscript verification (W10, D-189): the numbers of the exploration and improvement rounds
quoted in Section 6.3 (v3 exploration variants, v4 paired differences, timings), read from the stored summaries
and compared with the manuscript sentences. Read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_manuscript_numbers import MD, f, norm, signed  # noqa: E402

EX = ROOT / "runs/internal_cv_v3/explore_20261113"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    text = norm(MD.read_text(encoding="utf-8"))
    out = []

    def check(name, phrase, detail=""):
        ok = norm(phrase) in text
        out.append({"check": name, "ok": ok, "phrase": phrase, "detail": detail})

    def load(tag):
        return json.loads((EX / tag / "summary.json").read_text(encoding="utf-8"))["enrolled"]

    def delta(s):
        d = s["auroc_minus_reference"]
        return f"{signed(d['point'])} [{f(d['ci'][0]) if False else signed(d['ci'][0]).lstrip('+')}; {signed(d['ci'][1]).lstrip('+')}]"

    r384, r512, r768, c100, gray, l12 = (load(t) for t in ("R384", "R512", "R768", "C100", "GRAY", "L12"))
    check("R384", f"{f(r384['image_auroc'])} ở 256 × 384 ({delta(r384)})")
    check("R512", f"{f(r512['image_auroc'])} [{f(r512['auroc_ci'][0])}; {f(r512['auroc_ci'][1])}] ở 336 × 512 ({delta(r512)}")
    check("R768", f"{f(r768['image_auroc'])} ở 512 × 768 ({delta(r768)}")
    check("coreset 100%", delta(c100).replace("−0,000", "−0,000"))
    check("grey", delta(gray))
    check("layer1+layer2", f"{f(l12['image_auroc'])} ({delta(l12)}")
    check("12/36 at 336 x 512 q95", "12/36 ở 336 × 512")
    secs = {t: np.mean([float(r["seconds"]) for r in csv.DictReader((EX / t / "runs.csv").open(encoding="utf-8"))]) for t in ("V0", "R768", "L12")}
    out.append({"check": "R768 run time ~940 s", "ok": 900 < secs["R768"] < 980, "phrase": "khoảng 940 giây", "detail": f"{secs['R768']:.0f} s"})
    ratio = secs["L12"] / secs["V0"]
    ok = (norm("khoảng 8–9 lần") in text) or (norm("gần 9 lần") in text)
    out.append({"check": "layer1+layer2 slowdown", "ok": 8.0 <= ratio <= 9.2 and ok, "phrase": "khoảng 8–9 lần", "detail": f"ratio {ratio:.2f}"})
    v4 = json.loads((ROOT / "runs/internal_cv_v4/20261114-run01/summary.json").read_text(encoding="utf-8"))["paired"]["enrolled"]
    p = v4["P-D_v3"]["image_auroc"]
    ci = v4["P-D_v3"]["ci"]["image_auroc"]
    check("v4 P - D(v3)", f"{signed(p)} [{f(ci[0])}; {f(ci[1])}]")
    ci2 = v4["P-D"]["ci"]["image_auroc"]
    check("v4 P - max on the same model", f"0,000 [{signed(ci2[0]).lstrip('+')}; {f(ci2[1])}]")
    failed = [o for o in out if not o["ok"]]
    (args.out_dir / "verification_explore.json").write_text(json.dumps({"checks": len(out), "failed": failed, "results": out}, indent=1, ensure_ascii=False, default=lambda o: bool(o)), encoding="utf-8")
    print(len(out), "checks, failed", len(failed))
    for o in failed:
        print("FAIL", o["check"], "|", o["phrase"], "|", o["detail"])


if __name__ == "__main__":
    main()
