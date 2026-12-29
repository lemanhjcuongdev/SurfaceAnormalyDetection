"""Draw the schematic figures of the paper: inspection workflow, capture setup, pipeline and deployment architecture.

Both are diagrams, not photographs. Figure 2 uses the setup stated by the researcher on
08/11/2026 (D-133): camera on a fixed stand about 20 cm above the surface (estimate),
top-down with at most a few degrees of tilt, one ceiling lamp of about 5000 K, 2 s timer.
The field-of-view sizes are derived from the 69 mm equivalent focal length at 20 cm.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

FILL, EDGE, TEXT, GREY, TILT = "#edf3fa", "#2f557f", "#1f3550", "#8a8f96", "#b5651d"
plt.rcParams.update({"font.family": "Arial", "font.size": 9})

FULL_FRAME_DIAGONAL_MM = math.hypot(36, 24)
GATE_TEXT = "Cổng nhóm màu và\nhai ngưỡng q90, q95:\ngợi ý 4 trạng thái"
SQLITE_TEXT = ("Nhật ký SQLite: mã băm SHA-256 của ảnh,\nmô hình, ngưỡng, điểm, gợi ý, thời gian\n"
               "từng bước, xác nhận của người kiểm tra")


def field_of_view_cm(distance_cm: float, equivalent_focal_mm: float = 69.0) -> tuple[float, float]:
    """Short and long side of a 4:3 frame at the given distance, from the 35 mm equivalent focal length."""
    diagonal = distance_cm * FULL_FRAME_DIAGONAL_MM / equivalent_focal_mm
    return diagonal * 0.6, diagonal * 0.8


def box(ax, x, y, w, h, text, style="-", size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=FILL, edgecolor=EDGE, linewidth=1.3, linestyle=style))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=TEXT, fontsize=size, linespacing=1.25)


def arrow(ax, start, end, style="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=EDGE,
                                 linewidth=1.4, linestyle=style, shrinkA=0, shrinkB=0))


def figure1(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    w, gap = 2.72, 0.32
    xs = [0.05 + i * (w + gap) for i in range(5)]

    ax.text(xs[2], 7.85, "Chuẩn bị ngoại tuyến (trước khi vận hành)", fontsize=8.5, fontweight="bold", color=TEXT)
    box(ax, xs[2], 6.35, w, 1.15, "Ảnh OK xây dựng\nmô hình", style="--")
    box(ax, xs[3], 6.35, w, 1.15, "Ảnh OK hiệu chuẩn\n(vật mẫu riêng): hai\nngưỡng q90 và q95", style="--", size=7.5)

    ax.text(xs[0], 5.35, "Vận hành (đề xuất)", fontsize=8.5, fontweight="bold", color=TEXT)
    y, h = 3.75, 1.35
    texts = ["Sản phẩm sau\ncông đoạn sơn", "Chụp vùng bề mặt\n(camera cố định),\ncắt ROI",
             "Mô hình: điểm\nbất thường và\nbản đồ bất thường", "Cổng nhóm màu và\nhai ngưỡng: gợi ý\nbốn trạng thái",
             "Người kiểm tra\nxem bản đồ và\nxác nhận"]
    for x, text in zip(xs, texts):
        box(ax, x, y, w, h, text)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    for x in (xs[2], xs[3]):
        arrow(ax, (x + w / 2, 6.35), (x + w / 2, y + h), style="--")

    box(ax, xs[4], 1.55, w, 1.25, "OK: công đoạn tiếp\nNG: xử lý theo quy\ntrình chất lượng", size=7.5)
    box(ax, xs[3], 1.55, w, 1.25, "Lưu vết: ảnh, điểm,\ngợi ý và quyết định")
    arrow(ax, (xs[4] + w / 2, y), (xs[4] + w / 2, 2.8))
    arrow(ax, (xs[4] + 0.25, y), (xs[3] + w - 0.25, 2.8))
    ax.text(xs[0], 0.55, "Ảnh NG không dùng để xây dựng mô hình hay đặt ngưỡng; ảnh NG ngoài phần kiểm tra chỉ dùng để chọn cấu hình.\n"
            "Sơ đồ là quy trình đề xuất; quy trình chất lượng tại xưởng chưa được khảo sát.", fontsize=7.5, color=GREY)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure2(path: Path, distance_cm: float = 20.0) -> None:
    short_cm, long_cm = field_of_view_cm(distance_cm)
    roi_fraction = 1957 / 4000
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) side view, 1 unit = 1 cm
    ax.set_xlim(-16, 16)
    ax.set_ylim(-3.6, 31)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.01, 0.97, "(a) Nhìn ngang", fontsize=9, fontweight="bold", color=TEXT, va="top")
    ax.plot([-16, 16], [30, 30], color=GREY, linewidth=1)
    ax.add_patch(Rectangle((-14, 28.7), 6, 1.3, facecolor="#fff6d6", edgecolor=EDGE, linewidth=1))
    ax.text(-15.6, 27.9, "Đèn trần, ánh trắng\nhơi vàng (~5000 K)", va="top", fontsize=7, color=TEXT)
    ax.add_patch(Rectangle((-16, -1.2), 32, 1.2, facecolor="#e4e6e9", edgecolor=GREY, linewidth=0.8))
    ax.add_patch(Rectangle((-7, 0), 14, 1.6, facecolor="#cfd8e3", edgecolor=EDGE, linewidth=1))
    ax.text(0, -3.2, "Vật mẫu (bề mặt sơn) trên mặt bàn", ha="center", fontsize=7.5, color=TEXT)

    surface, camera_y = 1.6, 1.6 + distance_cm
    ax.plot([13, 13], [0, camera_y + 1.2], color=EDGE, linewidth=2.2)
    ax.plot([13, 3.6], [camera_y + 1.2, camera_y + 1.2], color=EDGE, linewidth=2.2)
    ax.text(9.0, 9.0, "Giá đỡ\ncố định", fontsize=7.5, color=TEXT)
    ax.add_patch(Rectangle((-3.6, camera_y), 7.2, 0.9, facecolor="#33475b", edgecolor="black", linewidth=0.8))
    ax.text(-3.6, camera_y + 2.6, "Galaxy S23+, tele 3×,\nhẹn giờ 2 giây, 1 ảnh/lần", fontsize=7, color=TEXT, va="bottom")

    half = long_cm / 2
    ax.add_patch(Polygon([(0, camera_y), (-half, surface), (half, surface)], closed=True,
                         facecolor=EDGE, alpha=0.08, edgecolor="none"))
    for sign in (-1, 1):
        ax.plot([0, sign * half], [camera_y, surface], color=EDGE, linewidth=0.8, linestyle=":")
    ax.plot([0, 0], [camera_y, surface], color=EDGE, linewidth=1, linestyle="--")
    tilt = math.radians(4)
    ax.plot([0, distance_cm * math.tan(tilt)], [camera_y, surface], color=TILT, linewidth=1, linestyle="--")
    ax.text(2.0, 16.6, "trục camera, lệch\nvài độ so với\nphương thẳng đứng", fontsize=6.5, color=TILT)
    ax.add_patch(Rectangle((2.2, surface), 2.6, 0.35, facecolor="#555b63", alpha=0.6, edgecolor="none"))
    ax.annotate("bóng điện thoại", xy=(4.4, surface + 0.3), xytext=(5.0, 5.4), fontsize=6.5, color=GREY,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.annotate("", xy=(-8, surface), xytext=(-8, camera_y), arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1))
    ax.text(-15.6, surface + distance_cm / 2, f"khoảng {distance_cm:.0f} cm\n(ước lượng)", fontsize=7.5,
            color=TEXT, va="center")

    # (b) image frame after EXIF rotation, portrait 3000 x 4000
    bx.set_xlim(-0.4, 4.4)
    bx.set_ylim(-1.5, 4.3)
    bx.set_aspect("equal")
    bx.axis("off")
    fig.text(0.62, 0.97, "(b) Khung ảnh và ROI cố định", fontsize=9, fontweight="bold", color=TEXT, va="top")
    frame_w, frame_h = 3.0, 4.0
    roi_h = frame_h * roi_fraction
    bx.add_patch(Rectangle((0, 0), frame_w, frame_h, facecolor="#e4e6e9", edgecolor=TEXT, linewidth=1))
    bx.add_patch(Rectangle((0, frame_h - roi_h), frame_w, roi_h, facecolor=FILL, edgecolor=EDGE, linewidth=1.6))
    bx.text(frame_w / 2, frame_h - roi_h / 2, "ROI cố định\nx = 0, y = 0\n3000 × 1957 px", ha="center", va="center",
            fontsize=8, color=TEXT)
    bx.text(frame_w / 2, (frame_h - roi_h) / 2, "Ngoài ROI\n(có bóng điện thoại)", ha="center", va="center",
            fontsize=7.5, color=GREY)
    bx.annotate("", xy=(0, -0.2), xytext=(frame_w, -0.2), arrowprops=dict(arrowstyle="<->", color=TEXT, lw=0.8))
    bx.text(frame_w / 2, -0.5, f"3000 px ≈ {short_cm:.1f} cm".replace(".", ","), ha="center", va="top",
            fontsize=7, color=TEXT)
    bx.annotate("", xy=(frame_w + 0.2, 0), xytext=(frame_w + 0.2, frame_h),
                arrowprops=dict(arrowstyle="<->", color=TEXT, lw=0.8))
    bx.text(frame_w + 0.3, frame_h / 2, f"4000 px\n≈ {long_cm:.0f} cm", va="center", fontsize=7, color=TEXT)
    bx.text(-0.4, -1.45, "Kích thước cm ước tính từ khoảng cách\n20 cm và tiêu cự tương đương 69 mm.",
            fontsize=6.5, color=GREY, va="bottom")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_pipeline(path: Path) -> None:
    """Inspection pipeline (section 4): frozen backbone, memory bank, calibration and post-processing kept apart."""
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 8.9)
    ax.axis("off")
    w, h = 2.7, 1.45
    xs = [0.1, 3.2, 6.3, 9.4, 12.4]

    ax.text(0.1, 8.5, "Chuẩn bị ngoại tuyến của mỗi lượt (chỉ ảnh OK, không có ảnh của phần kiểm tra)", fontsize=8.3, fontweight="bold", color=TEXT)
    yA = 6.75
    top = ["Ảnh OK xây dựng\nmô hình (ba phần),\ncắt cùng ROI", "Mạng đặc trưng\nđóng băng: Wide\nResNet50-2, layer2\nvà layer3",
           "Ngân hàng đặc\ntrưng, lấy mẫu\ncoreset 10%", "Ảnh OK hiệu chuẩn\nthuộc nhóm màu\nđã đăng ký", "Ngưỡng của lượt:\nphân vị 95% và\n90% (q95, q90)"]
    for x, text in zip(xs, top):
        box(ax, x, yA, w, h, text, style="--", size=7.3)
    for i in (0, 1, 3):
        arrow(ax, (xs[i] + w, yA + h / 2), (xs[i + 1], yA + h / 2), style="--")

    ax.text(0.1, 5.75, "Kiểm tra một ảnh", fontsize=8.3, fontweight="bold", color=TEXT)
    yB = 4.15
    mid = ["Ảnh và siêu dữ\nliệu (nhóm màu,\nphiên chụp)", "Xoay EXIF, cắt ROI\ncố định, đổi kích\nthước 256 × 256\nhoặc 336 × 512",
           "Láng giềng gần\nnhất trong ngân\nhàng đặc trưng:\nlưới điểm ô", "Gộp điểm mức ảnh:\nô lớn nhất, trung\nbình ô cao nhất,\nphân vị", "Cổng nhóm màu,\nso điểm với hai\nngưỡng của lượt"]
    for x, text in zip(xs, mid):
        box(ax, x, yB, w, h, text, size=7.3)
    for x0, x1 in zip(xs, xs[1:]):
        arrow(ax, (x0 + w, yB + h / 2), (x1, yB + h / 2))
    arrow(ax, (xs[2] + w / 2, yA), (xs[2] + w / 2, yB + h), style="--")
    arrow(ax, (xs[4] + w / 2, yA), (xs[4] + w / 2, yB + h), style="--")

    ax.text(0.1, 3.15, "Kết quả", fontsize=8.3, fontweight="bold", color=TEXT)
    yC = 1.55
    bottom = {4: "Gợi ý: đạt, cần xem\nlại, cảnh báo NG,\nchuyển người\nkiểm tra", 3: "Bản đồ lưới ô phủ\nảnh, ô điểm cao\nnhất đánh dấu", 2: "Người kiểm tra\nxác nhận OK hoặc\nNG, ghi chú",
              1: "Nhật ký cục bộ:\nmã băm, ngưỡng,\nđiểm, quyết định"}
    for i, text in bottom.items():
        box(ax, xs[i], yC, w, h, text, size=7.3)
    arrow(ax, (xs[4] + w / 2, yB), (xs[4] + w / 2, yC + h))
    for i in (4, 3, 2):
        arrow(ax, (xs[i], yC + h / 2), (xs[i - 1] + w, yC + h / 2))

    ax.text(0.1, 0.35, "Nét liền: luồng xử lý một ảnh. Nét đứt: chuẩn bị ngoại tuyến. Ảnh NG ngoài phần kiểm tra chỉ dùng để chọn\n"
            "kích thước đầu vào và cách gộp điểm trong mỗi lượt, không dùng để dựng mô hình hay đặt ngưỡng.", fontsize=7.2, color=GREY)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_architecture(path: Path) -> None:
    """Deployment architecture of the on-premise prototype (D-169): one local process, no outbound connection."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    ax.add_patch(Rectangle((2.95, 0.95), 11.95, 7.45, fill=False, edgecolor=GREY, linewidth=1.1, linestyle="--"))
    ax.text(3.1, 8.55, "Một máy tại chỗ (127.0.0.1), không gửi dữ liệu ra ngoài", fontsize=8.5, fontweight="bold", color=TEXT)

    w, h = 2.6, 1.3
    box(ax, 0.05, 6.55, w, h, "Ảnh JPEG: tệp ảnh\nhoặc camera trực\ntiếp (cố định)", size=7.5)
    box(ax, 3.2, 6.55, w, h, "Giao diện web:\nchọn nhóm màu,\ntải ảnh", size=7.5)
    box(ax, 6.2, 6.55, w, h, "API HTTP:\nnhận ảnh, kiểm tra\nnhóm màu", size=7.5)
    box(ax, 9.2, 6.55, w, h, "Tiền xử lý: xoay\nEXIF, cắt ROI,\n336 × 512", size=7.5)
    box(ax, 12.2, 6.55, w, h, "PatchCore: lưới\n42 × 64 ô, điểm =\nphân vị 99", size=7.5)
    for x0, x1 in ((2.65, 3.2), (5.8, 6.2), (8.8, 9.2), (11.8, 12.2)):
        arrow(ax, (x0, 7.2), (x1, 7.2))

    box(ax, 12.2, 4.2, w, h, GATE_TEXT, size=7)
    box(ax, 9.2, 4.2, w, h, "Bản đồ vùng\nnghi ngờ (ô cao\nnhất viền trắng)", size=7.5)
    box(ax, 6.2, 4.2, w, h, "Kết quả trên giao\ndiện: điểm, ngưỡng,\nbản đồ, gợi ý", size=7.5)
    box(ax, 3.2, 4.2, w, h, "Người kiểm tra\nxác nhận OK / NG\nvà ghi chú", size=7.5)
    arrow(ax, (13.5, 6.55), (13.5, 5.5))
    for x in (12.2, 9.2, 6.2):
        arrow(ax, (x, 4.85), (x - 0.4, 4.85))

    box(ax, 6.2, 1.55, 5.6, 1.45, SQLITE_TEXT, size=7)
    box(ax, 12.2, 1.55, w, 1.45, "Thư mục ảnh\nkết quả (cục bộ)", size=7.5)
    arrow(ax, (7.5, 4.2), (7.5, 3.0))
    arrow(ax, (4.5, 4.2), (6.6, 3.0))
    arrow(ax, (10.5, 4.2), (13.0, 3.0))

    box(ax, 0.05, 1.55, w, 2.2, "Chuẩn bị ngoại\ntuyến: ngân hàng\nđặc trưng từ ảnh\nOK; ngưỡng từ ảnh\nOK hiệu chuẩn", style="--", size=7.5)
    ax.text(0.05, 0.3, "Bốn trạng thái gợi ý: Đạt (điểm ≤ q90), Cần xem lại (q90 < điểm ≤ q95), Cảnh báo NG (điểm > q95), "
            "Chuyển người kiểm tra (nhóm màu chưa đăng ký).\nQuyết định cuối cùng do người kiểm tra xác nhận.", fontsize=7.5, color=GREY)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--only", choices=["all", "architecture"], default="all")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_architecture(args.out_dir / "hinh7_1_kien_truc.png")
    if args.only == "all":
        figure_pipeline(args.out_dir / "hinh4_1_quy_trinh.png")
        figure1(args.out_dir / "hinh1_quy_trinh_kiem_tra.png")
        figure2(args.out_dir / "hinh2_bo_tri_chup.png")
    print("written to", args.out_dir)


if __name__ == "__main__":
    main()
