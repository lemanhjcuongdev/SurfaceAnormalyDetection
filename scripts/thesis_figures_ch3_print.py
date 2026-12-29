"""Print versions, for the thesis (đề án), of the four Chapter 3 figures taken from the paper (Hình 3.4-3.7).

At the width planned in the thesis page budget the paper figures print their text at about 2.5-3 pt (D-250). This
script makes thesis copies whose text is 7 pt or larger at print size. Data and pictures are those of the paper:

  hinh3_4  localization examples (paper Figure 6.1). The 15 picture panels are cut from the paper figure and checked
           pixel by pixel against the figure of the saved core run (runs/internal_cv_core/figures01); they are laid
           out as 5 columns (examples) x 3 rows (ROI image, mask, map). The image selection is recomputed with the
           paper's fixed rules and must give the same five images. Labels come from the saved per-image table, with
           decimal commas.
  hinh3_5  digital-perturbation chart (paper Figure 6.2), redrawn from the same per_condition.csv at print size.
  hinh3_6  prototype interface (paper Figure 7.2). The stored record is shown again in headless Chrome with the
           machinery of make_english_interface_figure.py (no scoring, no model). The screen at the paper's size is
           compared with the paper figure; then only the result and confirmation part (#result) is captured at a
           narrower page width so that its text prints larger.
  hinh3_7  failure cases (paper Figure 6.3), panels cut and checked like hinh3_4, laid out one row per selection
           rule; the six images are recomputed with select_failure_cases and must match.

Usage (from D:/CUONG/PTIT):
  uv run --no-project --python .venv/Scripts/python.exe --with websocket-client python -X utf8 \
      scripts/thesis_figures_ch3_print.py --out-dir runs/thesis_figures_ch3_print
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from render_cv_v5_figures import (REVIEWED_TYPES, TYPE_LABELS, median_by_group, median_pick,  # noqa: E402
                                  select_failure_cases)

HK4 = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
PAPER_FIG = HK4 / "ARTICLE" / "figures"
CORE_FIG = ROOT / "runs" / "internal_cv_core" / "figures01"
NESTED = ROOT / "runs" / "internal_cv_core" / "20261126-nested01"
ROBUST = ROOT / "runs" / "internal_cv_core" / "20261126-robustness-nested01" / "per_condition.csv"
LOCALIZATION = ROOT / "runs" / "internal_main_v2" / "20261107-localization01" / "localization_per_image.csv"
METADATA = ROOT / "data" / "manifests" / "internal_v2" / "metadata_core.csv"

MM = 1 / 25.4
PANEL, GAP, LABEL_W, HEADER_H = (400, 262), 8, 250, 34  # layout constants of render_cv_v5_figures.py
FS, FS_SMALL = 8, 7  # print sizes in pt
plt.rcParams.update({"font.family": "Times New Roman", "font.size": FS, "axes.linewidth": 0.6})


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def vn(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def cut(image: np.ndarray, x: int, y: int) -> np.ndarray:
    return image[y:y + PANEL[1], x:x + PANEL[0]]


def checked_panels(name_paper: str, name_core: str, boxes: list[tuple[int, int]]) -> list[np.ndarray]:
    """Panels of the paper figure at the given top-left corners; each must equal the same panel of the core-run figure."""
    paper = np.asarray(Image.open(PAPER_FIG / name_paper).convert("RGB"))
    core = np.asarray(Image.open(CORE_FIG / name_core).convert("RGB"))
    assert paper.shape == core.shape, (paper.shape, core.shape)
    out = []
    for x, y in boxes:
        a, b = cut(paper, x, y), cut(core, x, y)
        assert a.shape == (PANEL[1], PANEL[0], 3) and np.array_equal(a, b), f"panel at {x},{y} differs"
        out.append(a)
    return out


def labels_data():
    per = {r["image_id"]: r for r in read_csv(NESTED / "per_image.csv")}
    types = {r["image_id"]: r["defect_type"] for r in read_csv(LOCALIZATION) if r["variant"] == "B"}
    meta = {r["image_id"]: r for r in read_csv(METADATA)}
    index = read_csv(CORE_FIG / "index.csv")
    return per, types, meta, index


def kind(image_id: str, types: dict) -> str:
    return TYPE_LABELS[types.get(image_id) or REVIEWED_TYPES.get(image_id, "chua_ghi")]


def mm_axes(fig, W, H, x, y, w, h):
    """Axes at x, y (mm from the top-left corner), size w x h mm, in a W x H mm figure."""
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_axis_off()
    return ax


# ------------------------------------------------------------------------------------------------ Hình 3.4
def fig34(out: Path) -> dict:
    per, types, meta, index = labels_data()
    ids = [r["image_id"] for r in index if r["figure"] == "6.1"]
    lo, hi = float(index[0]["scale_lo"]), float(index[0]["scale_hi"])
    # the paper's fixed rules (D-167): median score per defect type among masked images, OK at the median margin
    masked = [i for i, m in meta.items() if m.get("annotation_path") and i in per]
    picks = median_by_group([(types[i], float(per[i]["score"]), i) for i in masked])
    ok_pool = [(float(r["score"]) - float(r["threshold"]), i) for i, r in per.items()
               if r["label"] == "OK" and r["enrolled"] == "True"]
    again = [picks[t] for t in ["xuoc", "vet_ban_dom", "nhieu_loai", "viet_ve"]] + [median_pick(ok_pool)]
    assert again == ids, (again, ids)
    boxes = [(LABEL_W + c * (PANEL[0] + GAP), HEADER_H + r * (PANEL[1] + GAP)) for r in range(5) for c in range(3)]
    panels = checked_panels("hinh6_1_dinh_vi.png", "hinh6_1_dinh_vi_v5.png", boxes)

    W, left, gap, gap_v, top, bottom = 150.0, 5.0, 1.5, 1.2, 5.0, 13.5
    pw = (W - left - 4 * gap) / 5
    ph = pw * PANEL[1] / PANEL[0]
    H = top + 3 * ph + 2 * gap_v + bottom
    fig = plt.figure(figsize=(W * MM, H * MM))
    heads = ["Vết xước", "Vết bẩn/đốm", "Nhiều loại lỗi", "Vết viết vẽ", "Ảnh OK"]
    for c, image_id in enumerate(ids):
        r0 = per[image_id]
        x = left + c * (pw + gap)
        for r in range(3):
            ax = mm_axes(fig, W, H, x, top + r * (ph + gap_v), pw, ph)
            if r == 1 and r0["label"] == "OK":   # the paper draws this text inside the panel at ~3 pt
                ax.imshow(np.zeros((PANEL[1], PANEL[0], 3), np.uint8))
                ax.text(0.5, 0.5, "không có lỗi", color="white", ha="center", va="center", fontsize=FS_SMALL,
                        transform=ax.transAxes)
            else:
                ax.imshow(panels[c * 3 + r])
        fig.text((x + pw / 2) / W, 1 - (top - 1.2) / H, heads[c], ha="center", va="bottom", fontsize=FS)
        lines = [f"{r0['session']} · {r0['sample_id']} · {r0['label']}", f"điểm {vn(float(r0['score']))}",
                 f"ngưỡng {vn(float(r0['threshold']))}", f"cảnh báo: {'có' if r0['alert'] == '1' else 'không'}"]
        fig.text((x + pw / 2) / W, 1 - (top + 3 * ph + 2 * gap_v + 1.0) / H, "\n".join(lines), ha="center",
                 va="top", fontsize=FS_SMALL, linespacing=1.15)
        if heads[c] != "Ảnh OK":
            assert kind(image_id, types).lower() == heads[c].lower(), (image_id, kind(image_id, types))
    for r, name in enumerate(["Ảnh (ROI)", "Mặt nạ lỗi", "Bản đồ lưới ô"]):
        fig.text(1.2 / W, 1 - (top + r * (ph + gap_v) + ph / 2) / H, name, rotation=90, ha="left", va="center",
                 fontsize=FS)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return {"print_mm": [W, round(H, 1)], "panel_mm": round(pw, 1), "images": ids, "scale": [lo, hi],
            "min_font_pt": FS_SMALL}


# ------------------------------------------------------------------------------------------------ Hình 3.7
def fig37(out: Path) -> dict:
    per, types, meta, index = labels_data()
    ids = [r["image_id"] for r in index if r["figure"] == "6.2"]
    enrolled = [{"image_id": i, "label": r["label"], "alert": r["alert"], "score": r["score"],
                 "threshold": r["threshold"]} for i, r in per.items() if r["enrolled"] == "True"]
    again = [i for _, i in select_failure_cases(enrolled)]
    assert again == ids, (again, ids)
    boxes = []
    for k in range(6):
        x0, y0 = GAP + (k % 2) * (2 * (PANEL[0] + GAP) + GAP), HEADER_H + (k // 2) * (6 * 20 + 10 + PANEL[1] + GAP)
        boxes += [(x0 + c * (PANEL[0] + GAP), y0 + 6 * 20 + 10) for c in range(2)]
    panels = checked_panels("hinh6_2_ca_loi.png", "hinh6_2_ca_loi_v5.png", boxes)

    W, left, gap, pair_gap, top, case_h, row_gap = 150.0, 8.5, 1.2, 3.0, 4.5, 3.6, 2.2
    pw = (W - left - 2 * gap - pair_gap) / 4
    ph = pw * PANEL[1] / PANEL[0]
    H = top + 3 * (case_h + ph) + 2 * row_gap + 0.5
    fig = plt.figure(figsize=(W * MM, H * MM))
    rules = [("NG bỏ sót, tỷ số", "điểm/ngưỡng thấp nhất"), ("NG bỏ sót,", "sát ngưỡng nhất"),
             ("Cảnh báo giả, tỷ số", "điểm/ngưỡng cao nhất")]
    for col in range(4):
        x = left + col * (pw + gap) + (pair_gap - gap if col >= 2 else 0)
        fig.text((x + pw / 2) / W, 1 - (top - 1.0) / H, ["Ảnh (ROI)", "Bản đồ lưới ô"][col % 2], ha="center",
                 va="bottom", fontsize=FS)
    for k, image_id in enumerate(ids):
        r0, row, pair = per[image_id], k // 2, k % 2
        y = top + row * (case_h + ph + row_gap)
        x = left + pair * (2 * pw + gap + pair_gap)
        text = (f"{r0['session']} · {r0['sample_id']} · {kind(image_id, types)} · điểm {vn(float(r0['score']))}"
                f" / ngưỡng {vn(float(r0['threshold']))}")
        fig.text(x / W, 1 - (y + 0.4) / H, text, ha="left", va="top", fontsize=FS_SMALL)
        for c in range(2):
            ax = mm_axes(fig, W, H, x + c * (pw + gap), y + case_h, pw, ph)
            ax.imshow(panels[k * 2 + c])
        if pair == 0:
            fig.text(0.8 / W, 1 - (y + (case_h + ph) / 2) / H, "\n".join(rules[row]), rotation=90, ha="left",
                     va="center", fontsize=FS_SMALL, linespacing=1.1, multialignment="center")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return {"print_mm": [W, round(H, 1)], "panel_mm": round(pw, 1), "images": ids,
            "scale": [float(index[-1]["scale_lo"]), float(index[-1]["scale_hi"])], "min_font_pt": FS_SMALL}


# ------------------------------------------------------------------------------------------------ Hình 3.5
ORDER = ["nominal", "brightness_x0.8", "brightness_x0.9", "brightness_x1.1", "brightness_x1.2", "light_gradient_x",
         "shift_x_plus60", "shift_x_minus60", "shift_y_plus39", "shift_y_minus39", "rotate_plus2", "rotate_minus2"]
XLABELS = ["Chuẩn", "Sáng\n×0,8", "Sáng\n×0,9", "Sáng\n×1,1", "Sáng\n×1,2", "Đèn\nlệch\nngang", "Dịch\nngang\n+60 px",
           "Dịch\nngang\n−60 px", "Dịch\ndọc\n+39 px", "Dịch\ndọc\n−39 px", "Xoay\n+2°", "Xoay\n−2°"]


def fig35(out: Path) -> dict:
    rows = {r["condition"]: r for r in read_csv(ROBUST) if r["subset"] == "enrolled"}
    assert set(rows) == set(ORDER)
    n = {c: (int(rows[c]["ng"]), int(rows[c]["ok"])) for c in ORDER}
    assert all(v == (21, 136) for v in n.values())
    assert (int(rows["nominal"]["tp_q95"]), int(rows["nominal"]["fp_q95"])) == (8, 9)
    W, H = 150.0, 75.0
    fig, axes = plt.subplots(2, 1, figsize=(W * MM, H * MM), sharex=True, constrained_layout=True)
    x = np.arange(len(ORDER))
    series = {}
    for ax, q in zip(axes, ["q95", "q90"]):
        rec = [int(rows[c][f"tp_{q}"]) / 21 for c in ORDER]
        fpr = [int(rows[c][f"fp_{q}"]) / 136 for c in ORDER]
        series[q] = {"tp": [int(rows[c][f"tp_{q}"]) for c in ORDER], "fp": [int(rows[c][f"fp_{q}"]) for c in ORDER]}
        ax.plot(x, rec, marker="o", ms=3.2, lw=1.2, color="#1769aa", label="Tỷ lệ phát hiện (21 ảnh NG)")
        ax.plot(x, fpr, marker="s", ms=3.0, lw=1.2, ls="--", color="#d65f00", label="Tỷ lệ cảnh báo giả (136 ảnh OK)")
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6), [f"{int(round(v * 100))}%" for v in np.linspace(0, 1, 6)])
        ax.grid(axis="y", color="#d9d9d9", lw=0.5)
        ax.set_ylabel("Tỷ lệ")
        ax.set_title(q, loc="left", fontsize=FS, fontweight="bold", pad=2)
        ax.tick_params(labelsize=FS_SMALL, length=2, width=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=FS_SMALL, handlelength=2.6)
    axes[-1].set_xticks(x, XLABELS, fontsize=FS_SMALL, linespacing=1.05)
    axes[-1].set_xlabel("Điều kiện mô phỏng số trên ảnh", fontsize=FS)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return {"print_mm": [W, H], "min_font_pt": FS_SMALL, "counts": series}


# ------------------------------------------------------------------------------------------------ Hình 3.6
def fig36(out: Path, check_dir: Path, page_width: int, port: int) -> dict:
    import make_english_interface_figure as ui

    work = Path(tempfile.mkdtemp(prefix="thesis_fig3_6_"))
    shutil.copytree(ui.RUN / "data", work / "data")
    server, store = ui.serve(work / "data")
    url = f"http://127.0.0.1:{server.server_address[1]}/?camera=1&colour=bac_mo&operator=thu"
    chrome = subprocess.Popen(
        [ui.CHROME, "--headless=new", "--disable-gpu", f"--remote-debugging-port={port}", "--remote-allow-origins=*",
         f"--user-data-dir={work / 'profile'}", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
         f"--use-file-for-fake-video-capture={ui.RUN / 'fake.mjpeg'}", "--lang=vi", "--window-size=1200,1836",
         "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        page = ui.Page(port)
        page.call("Page.enable")
        page.call("Emulation.setDeviceMetricsOverride", width=ui.VIEWPORT[0], height=ui.VIEWPORT[1],
                  deviceScaleFactor=1, mobile=False)
        page.call("Page.addScriptToEvaluateOnNewDocument", source=ui.ANSWER_WITH_RECORD)
        page.call("Page.navigate", url=url)
        for _ in range(60):
            time.sleep(0.5)
            if (page.js("document.getElementById('camState')?.textContent") or "").startswith("Đã kiểm tra"):
                break
        else:
            raise RuntimeError("the inspection did not finish")
        time.sleep(1.5)
        screen = page.shot()
        page.js("clearInterval(timer); document.querySelector('video').pause(); true")
        page.call("Emulation.setDeviceMetricsOverride", width=page_width, height=2600, deviceScaleFactor=2,
                  mobile=False)
        time.sleep(1.5)
        rect = json.loads(page.js("JSON.stringify(document.getElementById('result').getBoundingClientRect())"))
        sizes = json.loads(page.js(
            "JSON.stringify([...document.querySelectorAll('#result *')].filter(e => e.offsetParent && "
            "[...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())).map(e => "
            "parseFloat(getComputedStyle(e).fontSize)))"))
        clip = {"x": rect["left"], "y": rect["top"], "width": rect["width"], "height": rect["height"], "scale": 1}
        import base64
        import io
        data = page.call("Page.captureScreenshot", format="png", clip=clip, captureBeyondViewport=True)["data"]
        shot = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        page.ws.close()
    finally:
        chrome.terminate()
        server.shutdown()
        store.close()
    screen.save(check_dir / "giao_dien_kho_bai_bao.png")
    same = ui.different(screen, Image.open(PAPER_FIG / "hinh7_2_giao_dien.png").convert("RGB"))
    shot.save(out, dpi=(300, 300))
    print_w = 150.0
    css_to_pt = print_w / rect["width"] / 0.3528
    return {"page_width_css": page_width, "result_css": [round(rect["width"]), round(rect["height"])],
            "png_px": list(shot.size), "print_mm": [print_w, round(print_w * rect["height"] / rect["width"], 1)],
            "font_px_min_max": [min(sizes), max(sizes)], "min_font_pt": round(min(sizes) * css_to_pt, 1),
            "body_font_pt": round(13 * css_to_pt, 1), "paper_screen_vs_paper_figure": same}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ui-width", type=int, default=860)
    parser.add_argument("--port", type=int, default=9348)
    parser.add_argument("--only", nargs="*", default=["3_4", "3_5", "3_6", "3_7"])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    old = args.out_dir / "summary.json"
    summary = json.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
    summary |= {"sources": {p.name: sha(p) for p in [PAPER_FIG / "hinh6_1_dinh_vi.png", PAPER_FIG / "hinh6_2_ca_loi.png",
                                                     PAPER_FIG / "hinh7_2_giao_dien.png", ROBUST, NESTED / "per_image.csv"]}}
    makers = {"3_4": ("hinh3_4_dinh_vi.png", fig34), "3_5": ("hinh3_5_nhieu_so.png", fig35),
              "3_7": ("hinh3_7_ca_sai.png", fig37)}
    for key in args.only:
        if key == "3_6":
            summary["3_6"] = fig36(args.out_dir / "hinh3_6_giao_dien.png", args.out_dir, args.ui_width, args.port)
        else:
            name, make = makers[key]
            summary[key] = make(args.out_dir / name)
        print(key, json.dumps(summary[key], ensure_ascii=False))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
