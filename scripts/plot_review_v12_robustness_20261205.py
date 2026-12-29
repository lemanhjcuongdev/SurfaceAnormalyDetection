"""Render the prespecified digital-perturbation comparison in Vietnamese and English."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\CUONG\PTIT")
SOURCE = ROOT / "runs/internal_cv_core/20261126-robustness-nested01/per_condition.csv"
DEST = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4\ARTICLE\figures")

ORDER = ["nominal", "brightness_x0.8", "brightness_x0.9", "brightness_x1.1", "brightness_x1.2",
         "light_gradient_x", "shift_x_plus60", "shift_x_minus60", "shift_y_plus39", "shift_y_minus39",
         "rotate_plus2", "rotate_minus2"]
LABELS = {
    "vi": ["Chuẩn", "Sáng\n×0,8", "Sáng\n×0,9", "Sáng\n×1,1", "Sáng\n×1,2", "Đèn lệch\nngang",
           "Dịch ngang\n+60 px", "Dịch ngang\n−60 px", "Dịch dọc\n+39 px", "Dịch dọc\n−39 px", "Xoay\n+2°", "Xoay\n−2°"],
    "en": ["Nominal", "Brightness\n×0.8", "Brightness\n×0.9", "Brightness\n×1.1", "Brightness\n×1.2",
           "Horizontal light\ngradient", "Shift x\n+60 px", "Shift x\n−60 px", "Shift y\n+39 px", "Shift y\n−39 px",
           "Rotation\n+2°", "Rotation\n−2°"],
}


def main() -> None:
    data = [r for r in csv.DictReader(SOURCE.open(encoding="utf-8-sig")) if r["subset"] == "enrolled"]
    rows = {r["condition"]: r for r in data}
    if set(rows) != set(ORDER):
        raise ValueError(f"Condition set changed: {sorted(rows)}")
    DEST.mkdir(parents=True, exist_ok=True)
    for lang in ("vi",):  # the English chart is made by make_english_figures.py (same drawing, D-242)
        labels = LABELS[lang]
        recall95 = [int(rows[c]["tp_q95"]) / int(rows[c]["ng"]) for c in ORDER]
        fpr95 = [int(rows[c]["fp_q95"]) / int(rows[c]["ok"]) for c in ORDER]
        recall90 = [int(rows[c]["tp_q90"]) / int(rows[c]["ng"]) for c in ORDER]
        fpr90 = [int(rows[c]["fp_q90"]) / int(rows[c]["ok"]) for c in ORDER]
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
        for ax, rec, fpr, q in [(axes[0], recall95, fpr95, "q95"), (axes[1], recall90, fpr90, "q90")]:
            x = np.arange(len(ORDER))
            ax.plot(x, rec, marker="o", linewidth=2.1, color="#1769aa", label="Recall" if lang == "en" else "Tỷ lệ phát hiện")
            ax.plot(x, fpr, marker="s", linewidth=2.1, color="#d65f00", label="False-alarm rate" if lang == "en" else "Tỷ lệ cảnh báo giả")
            ax.set_ylim(0, 1)
            ax.set_yticks(np.linspace(0, 1, 6), [f"{int(v*100)}%" for v in np.linspace(0, 1, 6)])
            ax.grid(axis="y", color="#d9d9d9", linewidth=.7)
            ax.set_ylabel("Rate" if lang == "en" else "Tỷ lệ")
            ax.set_title(q, loc="left", fontweight="bold")
            ax.legend(loc="upper left", ncol=2, frameon=False)
        axes[-1].set_xticks(np.arange(len(ORDER)), labels, rotation=0, ha="center", fontsize=8.5)
        axes[-1].set_xlabel("Digitally simulated image-capture perturbation" if lang == "en" else "Điều kiện nhiễu ảnh mô phỏng số")
        title = ("Detection and false-alarm rates under digital perturbations" if lang == "en"
                 else "Tỷ lệ phát hiện và cảnh báo giả dưới nhiễu số")
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.text(.5, -.015, ("Locked thresholds; 21 registered NG and 136 registered OK images. Digital simulation only."
                             if lang == "en" else
                             "Ngưỡng đã khóa; 21 ảnh NG và 136 ảnh OK đã đăng ký. Chỉ mô phỏng số, không phải biến thiên vật lý."),
                 ha="center", fontsize=9)
        fig.savefig(DEST / f"fig6_2_digital_robustness_{lang}.png", dpi=300, bbox_inches="tight")
        fig.savefig(DEST / f"fig6_2_digital_robustness_{lang}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"rendered {lang}: q95 recall {recall95}; q95 FPR {fpr95}; q90 recall {recall90}; q90 FPR {fpr90}")


if __name__ == "__main__":
    main()
