"""Build the blind second-reader label audit set (internal review v1.1, comment M3; D-214).

The set is declared before any answer exists:
  Part A (required): the 48 images relabelled OK -> NG in S04-S07 (manifest relabelled_ng_s04_s07.csv),
          30 OK control images (5 per session, numpy default_rng(42), sorted image_id within session),
          and the two missed NG images of S08 that were never reviewed (M13).
  Examples (shown with the mask outline, never rated): for each defect type in the order xuoc, vet_ban_dom,
          nhieu_loai, the first masked NG image (sorted image_id) that is not in Part A.
  Part B (optional): every other image of the 252.

Each image gets a random 4-character code (default_rng(20261202)). The public site holds only the ROI crop
(EXIF orientation, ROI [0, 0, 3000, 1957], resized to 2000 x 1305, JPEG without metadata) and the code; the
code -> image mapping, labels and roles stay in the local run directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

MANIFEST_DIR = ROOT / "data/manifests/internal_v2"
REGISTRY = ROOT / "data/metadata/INTERNAL_IMAGE_REGISTRY.xlsx"
TEMPLATE = ROOT / "tools/label_review_site"
ROI = [0, 0, 3000, 1957]
OUT_SIZE = (2000, 1305)
FN_S08 = ["S08-20261029_195059", "S08-20261029_195653"]
EXAMPLE_TYPES = [("xuoc", "Vết xước"), ("vet_ban_dom", "Vết bẩn hoặc đốm"), ("nhieu_loai", "Nhiều loại lỗi")]
ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_generated_site_files(site: Path, template: Path) -> None:
    """Replace only this generator's outputs, preserving other site versions."""
    if not site.exists():
        return
    root = site.resolve()
    managed = {"img", "ex", "items.json"} | {p.name for p in template.iterdir() if p.is_file()}
    for name in managed:
        target = site / name
        if target.is_symlink():
            raise ValueError(f"Refusing to replace a symbolic link: {target}")
        if not target.exists():
            continue
        if target.resolve().parent != root:
            raise ValueError(f"Output is outside the intended site: {target}")
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()


def offline_review(directory: Path, expected_count: int = 117) -> None:
    """Compile the existing review UI locally. Never rebuild, resize or publish sealed images."""
    codes = json.loads((directory / "items.js").read_text(encoding="utf8").strip().removeprefix("const codes=").removesuffix(";"))
    if expected_count < 1 or len(codes) != expected_count or len(set(codes)) != expected_count or any(
        len(c) != 12 or set(c) - set("0123456789ABCDEF") or not (directory / "images" / (c + ".png")).is_file()
        for c in codes
    ):
        raise ValueError(f"Expected {expected_count} unique anonymous ROI files")
    html = (TEMPLATE / "index.html").read_text(encoding="utf8")
    css = (TEMPLATE / "style.css").read_text(encoding="utf8")
    js = (TEMPLATE / "app.js").read_text(encoding="utf8")
    prefix = html[:html.index('<section id="intro"')]
    prefix = prefix.replace('<link rel="stylesheet" href="style.css">', """<meta http-equiv="Content-Security-Policy"
        content="default-src 'none'; img-src file: 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; form-action 'none'">
        <style>""" + css + ".viewer.zoom .imgwrap{width:3000px}#rate .nav{flex-wrap:wrap}</style>")
    intro = """<section id="intro" hidden>
      <h1>Rà 117 ảnh bề mặt</h1>
      <p>Chỉ xét vùng ảnh hiển thị. Chấm một mình, không tra nhãn cũ, điểm hoặc bản đồ.</p>
      <div class="card"><h2>Tiêu chí đánh giá</h2>
      <p><b>Có lỗi (NG)</b> khi thấy ít nhất một phần vết xước, đốm bẩn, nét viết hoặc lỗi khác trong vùng ảnh.</p>
      <p><b>Tốt (OK)</b> khi không thấy lỗi. Gờ, lỗ theo thiết kế và phản sáng tự chúng không phải lỗi.</p>
      <p><b>Không chắc</b> khi ảnh khó đọc hoặc khó phân biệt vết với ánh sáng hay kết cấu.</p>
      <p>Phóng to để xem kỹ. Có thể bấm lên ảnh để đánh dấu vị trí lỗi. Ghi lý do cho từng ảnh.
      Mức 1 là phân vân, 2 là khá chắc và 3 là rất chắc.</p></div>
      <div class="card"><label>Mã người chấm <input id="raterName" placeholder="TG01"></label>
      <label>Vai trò <select id="raterExp"><option value="">Chọn vai trò</option>
      <option value="author">Tác giả tự rà</option><option value="qc">Người kiểm tra QC</option>
      <option value="other">Người xem khác</option></select></label>
      <button id="startBtn" class="primary">Bắt đầu</button><p id="introNote" class="warn"></p></div>
      <p>Lưu ngoại tuyến trong trình duyệt này. Dùng cùng tệp, máy và hồ sơ trình duyệt để tiếp tục.
      Tải CSV trước khi nghỉ. Mỗi người dùng một hồ sơ trình duyệt riêng.</p><div id="examples" hidden></div></section>"""
    body = html[html.index('<section id="rate"'):html.index('<script src="config.js">')]
    body = body.replace("Không xem được", "Không chắc").replace("Ghi chú (không bắt buộc)", "Lý do và vị trí quan sát")
    body = body.replace('<button id="prevBtn"', '<button id="partial" type="button">Tải CSV hiện tại</button><button id="prevBtn"')
    for button in ("resendBtn", "copyBtn"):
        body = body.replace(f'id="{button}"', f'hidden id="{button}"')
    body = body.replace("Nếu dòng trạng thái ở trên báo chưa gửi được, hãy bấm “Tải kết quả” và gửi tệp cho người đã nhờ bạn.", "Giữ tệp CSV cuối cùng.")
    body = body.replace("Gửi lại toàn bộ câu trả lời", "").replace("Đổi người đánh giá trên máy này", "")
    intro = intro.replace("Rà 117 ảnh bề mặt", f"Rà {expected_count} ảnh bề mặt")
    key = hashlib.sha256(json.dumps(codes).encode()).hexdigest()[:16]
    init = f"window.OFFLINE_CODES={json.dumps(codes)};window.OFFLINE_SET='{key}';"
    previous = directory / "previous_set.txt"
    if previous.exists():
        previous_key = previous.read_text(encoding="ascii").strip()
        if len(previous_key) != 16 or set(previous_key) - set("0123456789abcdef") or previous_key == key:
            raise ValueError("Invalid previous review ID")
        init += f"window.OFFLINE_PREVIOUS='{previous_key}';"
        intro = intro.replace(f"Rà {expected_count} ảnh bề mặt", f"Rà {expected_count} ảnh bề mặt (v2)")
    (directory / "index.html").write_text(prefix + intro + body + "<script>" + init + js + "</script></body></html>", encoding="utf8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/label_audit_20261202")
    parser.add_argument("--site-dir", type=Path, default=ROOT / "artifacts/label_review_site")
    parser.add_argument("--skip-images", action="store_true", help="only rebuild lists and static files")
    parser.add_argument("--offline-dir", type=Path, help="Existing anonymous ERX package, local only")
    parser.add_argument("--offline-count", type=int, default=117, help="Expected number of images in the offline set")
    args = parser.parse_args()
    if args.offline_dir:
        offline_review(args.offline_dir, expected_count=args.offline_count)
        return

    import pandas as pd
    from PIL import Image, ImageFilter

    from run_internal_experiment import load_mask, load_view, read_csv

    meta = {r["image_id"]: r for r in read_csv(MANIFEST_DIR / "metadata.csv")}
    relabelled = [r["image_id"] for r in read_csv(MANIFEST_DIR / "relabelled_ng_s04_s07.csv")]
    assert len(meta) == 252 and len(relabelled) == 48 and all(meta[i]["label"] == "NG" for i in relabelled)
    ng_sheet = pd.read_excel(REGISTRY, "Anh_NG")
    defect_type = dict(zip(ng_sheet.image_id.astype(str), ng_sheet.defect_type.astype(str)))

    rng = np.random.default_rng(42)
    ok_controls: list[str] = []
    for session in sorted({m["capture_session"] for m in meta.values()}):
        pool = sorted(i for i, m in meta.items() if m["capture_session"] == session and m["label"] == "OK")
        ok_controls += sorted(rng.choice(pool, size=5, replace=False).tolist())
    part_a = relabelled + ok_controls + FN_S08
    assert len(set(part_a)) == 80

    masked = sorted(i for i, m in meta.items() if m["annotation_path"])
    examples = []
    for key, name in EXAMPLE_TYPES:
        pick = next(i for i in masked if defect_type.get(i) == key and i not in part_a)
        examples.append((pick, name))
    example_ids = {i for i, _ in examples}
    part_b = sorted(i for i in meta if i not in set(part_a) | example_ids)
    assert len(part_a) + len(part_b) + len(examples) == 252

    code_rng = np.random.default_rng(20261202)
    codes: set[str] = set()
    while len(codes) < len(part_a) + len(part_b):
        codes.add("".join(code_rng.choice(list(ALPHABET), size=4)))
    code_list = sorted(codes)
    code_rng.shuffle(code_list)

    rows = []
    for (image_id, part), code in zip([(i, "A") for i in part_a] + [(i, "B") for i in part_b], code_list):
        m = meta[image_id]
        role = ("relabelled_ng" if image_id in relabelled else "ok_control" if image_id in ok_controls
                else "missed_ng_s08" if image_id in FN_S08 else "part_b")
        rows.append({"code": code, "part": part, "role": role, "image_id": image_id, "sample_id": m["sample_id"],
                     "session": m["capture_session"], "label_registry": m["label"],
                     "defect_type": defect_type.get(image_id, ""), "image_sha256": m["image_sha256"]})

    args.run_dir.mkdir(parents=True, exist_ok=True)
    mapping = args.run_dir / "mapping.csv"
    with mapping.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    site = args.site_dir
    clean_generated_site_files(site, TEMPLATE)
    site.mkdir(parents=True, exist_ok=True)
    for item in TEMPLATE.iterdir():
        if item.is_file():
            shutil.copy2(item, site / item.name)
    (site / "img").mkdir(exist_ok=True)
    (site / "ex").mkdir(exist_ok=True)

    public_items = sorted(({"code": r["code"], "part": r["part"]} for r in rows), key=lambda r: r["code"])
    public_examples = [{"file": f"ex/vi_du_{k + 1}.jpg", "type": name} for k, (_, name) in enumerate(examples)]
    (site / "items.json").write_text(json.dumps({"items": public_items, "examples": public_examples},
                                                ensure_ascii=False, indent=0), encoding="utf-8")

    thumbs = []
    if not args.skip_images:
        for r in rows:
            view = load_view(Path(meta[r["image_id"]]["image_path"]), "roi", ROI).resize(OUT_SIZE, Image.Resampling.LANCZOS)
            view.save(site / "img" / f"{r['code']}.jpg", "JPEG", quality=85, optimize=True, progressive=True)
            thumbs.append((r, view.resize((300, 196))))
        hk4 = Path(meta[masked[0]]["image_path"]).parents[2]
        for k, (image_id, _) in enumerate(examples):
            view = load_view(Path(meta[image_id]["image_path"]), "roi", ROI).resize(OUT_SIZE, Image.Resampling.LANCZOS)
            mask = load_mask(hk4 / meta[image_id]["annotation_path"], "roi", ROI, (OUT_SIZE[1], OUT_SIZE[0]))
            m = Image.fromarray(mask * 255)
            edge = np.asarray(m.filter(ImageFilter.MaxFilter(9))) > 0
            edge &= ~(np.asarray(m.filter(ImageFilter.MinFilter(9))) > 0)
            arr = np.asarray(view).copy()
            arr[edge] = (230, 20, 20)
            Image.fromarray(arr).save(site / "ex" / f"vi_du_{k + 1}.jpg", "JPEG", quality=85, optimize=True)
            thumbs.append(({"code": f"VD{k + 1}", "part": "ex", "role": "example", "image_id": image_id},
                           Image.fromarray(arr).resize((300, 196))))
        cols, per_sheet = 8, 64
        for sheet in range(0, len(thumbs), per_sheet):
            chunk = thumbs[sheet:sheet + per_sheet]
            canvas = Image.new("RGB", (cols * 304, ((len(chunk) + cols - 1) // cols) * 200), "white")
            for k, (_, thumb) in enumerate(chunk):
                canvas.paste(thumb, ((k % cols) * 304, (k // cols) * 200))
            canvas.save(args.run_dir / f"contact_sheet_{sheet // per_sheet + 1}.jpg", quality=80)

    summary = {
        "declared": "2026-12-02 (D-214), before any second-reader answer",
        "part_a": {"relabelled_ng": len(relabelled), "ok_controls": len(ok_controls), "missed_ng_s08": len(FN_S08),
                   "total": len(part_a), "ok_control_rule": "5 per capture session, numpy default_rng(42).choice "
                                                            "without replacement over sorted image_id"},
        "part_b": len(part_b),
        "examples": [{"image_id": i, "type": n} for i, n in examples],
        "codes": "4 characters, numpy default_rng(20261202)",
        "image_processing": "EXIF orientation, ROI [0, 0, 3000, 1957], LANCZOS resize to 2000 x 1305, JPEG q85, no EXIF",
        "mapping_sha256": sha256(mapping),
        "items_json_sha256": sha256(site / "items.json"),
    }
    (args.run_dir / "selection.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
