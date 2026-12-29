"""Assemble the defence/review archive of the project (W10, D-189): code, configs, manifests, models, results, paper
and verification outputs, with a SHA-256 manifest. Raw photographs are never copied. Local only (artifacts/ is git
ignored). Usage: build_defence_archive.py --out artifacts/archive_v1.0_20261125
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HK4 = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
HF = Path(os.path.expanduser("~")) / ".cache/huggingface/hub"
IMAGE_EXT = {".jpg", ".jpeg", ".heic", ".dng"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run(cmd, cwd=ROOT) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout or "") + (("\n[stderr] " + r.stderr) if r.returncode else "")


def copy(src: Path, dst: Path, log: list, pattern: str = "**/*", skip=()) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return
    if not src.is_dir():
        log.append(f"missing: {src}")
        return
    for f in src.glob(pattern):
        if not f.is_file() or f.suffix.lower() in IMAGE_EXT or any(s in f.parts for s in ("__pycache__", ".git")) or f.name.startswith("~$") or any(s in str(f) for s in skip):
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--edition", choices=["v1.0", "core"], default="v1.0",
                    help="core: paper v1.1 on the core data without S06 (D-193..D-206); patchcore_core models come from archive_v5_models.py")
    a = ap.parse_args()
    out = (ROOT / a.out) if not a.out.is_absolute() else a.out
    log: list[str] = []
    out.mkdir(parents=True, exist_ok=True)
    E = EDITIONS[a.edition]

    # 1. code
    code = out / "code"
    code.mkdir(exist_ok=True)
    (code / "HEAD.txt").write_text(run(["git", "log", "--oneline", "-15"]) + "\n" + run(["git", "status", "--short"]), encoding="utf-8")
    subprocess.run(["git", "bundle", "create", str(code / "repository.bundle"), "--all"], cwd=ROOT, check=True, capture_output=True)
    (code / "uncommitted.diff").write_text(run(["git", "diff", "HEAD"]), encoding="utf-8")
    untracked = [x for x in run(["git", "ls-files", "--others", "--exclude-standard"]).splitlines() if x.strip()]
    for rel in untracked:
        copy(ROOT / rel, code / "untracked" / rel, log)
    for d in ("scripts", "src", "tests", "configs", "tools"):
        copy(ROOT / d, code / "working_tree" / d, log)
    for f in ("pyproject.toml", "uv.lock", ".gitignore"):
        copy(ROOT / f, code / "working_tree" / f, log)

    # 2. environment
    env = out / "environment"
    env.mkdir(exist_ok=True)
    py = str(ROOT / ".venv/Scripts/python.exe")
    (env / "pip_freeze.txt").write_text(run(["uv", "pip", "freeze", "--python", py]), encoding="utf-8")
    import torch
    info = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "cuda_version": torch.version.cuda}
    (env / "system.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    (env / "nvidia_smi.txt").write_text(run(["nvidia-smi"]), encoding="utf-8")

    # 3. manifests, registry, folds, ROI (no raw photographs)
    man = out / "manifests"
    copy(ROOT / "data/manifests", man / "data_manifests", log)
    copy(ROOT / "data/metadata", man / "data_metadata", log)
    copy(ROOT / "configs/roi", man / "roi", log)
    for name in E["folds"]:
        copy(ROOT / "runs" / name / "folds.csv", man / "folds" / name.replace("/", "_") / "folds.csv", log)

    # 4. models
    md = out / "models"
    copy(ROOT / E["prototype"], md / "prototype_run0", log)
    for r in range(5):
        base = ROOT / E["efficientad"]
        copy(base / f"run{r}_efficientad.pt", md / "efficientad_s" / f"run{r}_efficientad.pt", log)
        copy(base / f"run{r}_done.json", md / "efficientad_s" / f"run{r}_done.json", log)
    for m in ("models--timm--wide_resnet50_2.racm_in1k", "models--timm--resnet18.a1_in1k"):
        src = HF / m
        for f in src.rglob("*"):
            if f.is_file() and f.suffix in (".safetensors", ".json", ".bin"):
                dst = md / "pretrained_backbones" / m / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f.resolve() if f.is_symlink() else f, dst)
    # patchcore_v5 was built by archive_v5_models.py directly into md / "patchcore_v5"

    # 5. results (summaries, per-image scores, run metadata; heavy caches and figures of raw photos are kept out)
    res = out / "results"
    runs = ROOT / "runs"
    for name in E["results"]:
        # model weights already archived under models/, EfficientAD checkpoints are not copied twice, engines and caches skipped
        copy(runs / name, res / name, log, skip=("engine", "_efficientad.pt", "heatmaps", "20261107-internal-states", "memory_bank.pt"))
    for f in E["logs"]:
        copy(runs / f, res / f, log)

    # 6. paper and reports
    doc = out / "paper"
    for f in ("MANUSCRIPT.md",):
        copy(HK4 / "ARTICLE" / f, doc / f, log)
    for f in sorted((HK4 / "ARTICLE" / E["paper"]).glob("*.docx")):
        copy(f, doc / f.name, log)
    for w in ("W8", "W9", "W10"):
        copy(HK4 / "WEEKLY_REPORT" / w, doc / "weekly_reports" / w, log, pattern="*.md")
    copy(HK4 / "RESOURCES" / "PROJECT_KNOWLEDGE.md", doc / "PROJECT_KNOWLEDGE.md", log)
    copy(HK4 / "REFERENCES" / "READING_NOTES.md", doc / "READING_NOTES.md", log)
    copy(HK4 / "ARTICLE" / "figures", doc / "figures", log)

    # 7. readme and the integrity checker
    (out / "README.txt").write_text(E["readme"].strip() + "\n", encoding="utf-8")
    (out / "verify_archive.py").write_text(VERIFY.strip() + "\n", encoding="utf-8")
    (out / "ARCHIVE_LOG.txt").write_text("\n".join(log) or "no missing inputs", encoding="utf-8")

    # 8. hash manifest of every file
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST_SHA256.csv")
    total = 0
    with (out / "MANIFEST_SHA256.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "bytes", "sha256"])
        for p in files:
            size = p.stat().st_size
            total += size
            w.writerow([p.relative_to(out).as_posix(), size, sha(p)])
    print(f"files {len(files)}, size {total / 2 ** 20:.0f} MiB, missing inputs {len(log)}")
    for x in log:
        print("  ", x)


README = """
Gói lưu trữ phục vụ phản biện và bảo vệ - Nghiên cứu xây dựng hệ thống phát hiện bất thường trên bề mặt sản phẩm bằng thị giác máy tính
Lập ngày 25/11/2026. Phiên bản bài báo v1.0.

NỘI DUNG
  code/          Kho mã (repository.bundle: toàn bộ lịch sử git), HEAD.txt, uncommitted.diff, untracked/ (script mới chưa
                 đưa vào git), working_tree/ (bản sao scripts, src, tests, configs, tools, uv.lock, pyproject.toml).
  environment/   pip_freeze.txt, system.json, nvidia_smi.txt.
  manifests/     data_manifests (tệp kê khai dữ liệu tự thu và MVTec AD tile), data_metadata (sổ đăng ký), ROI, bảng chia phần.
  models/        patchcore_v5/ (5 mô hình đóng băng của protocol v5: memory_bank.pt + model.json + gate_summary.csv),
                 prototype_run0/ (mô hình nguyên mẫu), efficientad_s/ (5 checkpoint), pretrained_backbones/.
  results/       Đầu ra thô: điểm từng ảnh, ngưỡng, bảng chọn, tóm tắt, metadata lần chạy, kết quả chạy lại sạch,
                 độ bền vững, định vị, phép đo độ trễ, kiểm tra rò rỉ dữ liệu và kiểm chuẩn số liệu.
  paper/         Bài báo (Markdown, Word), hình, báo cáo tuần 8-10, sổ tri thức và ghi chú đọc tài liệu.
  MANIFEST_SHA256.csv  Mã băm SHA-256 và kích thước của mọi tệp.

KIỂM TRA TOÀN VẸN
  python verify_archive.py    (trong thư mục này; so mã băm mọi tệp với MANIFEST_SHA256.csv)

TÁI LẬP KẾT QUẢ CHÍNH (trên máy có ảnh gốc và môi trường theo uv.lock)
  1. git clone repository.bundle -b main ; áp dụng uncommitted.diff và untracked/ nếu cần (kết quả chính chỉ cần mã đã commit).
  2. Đặt dữ liệu ảnh theo đường dẫn trong manifests/ (ảnh gốc KHÔNG nằm trong gói này).
  3. bash runs/clean_rerun_20261124.sh (mẫu lệnh) để chạy lại v3, v5 và MVTec; so bằng scripts/compare_clean_rerun.py.
  4. Kiểm chuẩn số liệu: scripts/verify_manuscript_numbers.py, verify_manuscript_text.py, verify_manuscript_explore.py.

KHÔNG CÓ TRONG GÓI
  Ảnh thô của xưởng, ảnh NG/OK gốc và mặt nạ lỗi. Mã băm SHA-256 của ảnh có trong tệp kê khai.

TRẠNG THÁI NGHIÊN CỨU
  Nghiên cứu cơ bản hoàn tất; từ 30/11/2026 không phát triển thêm mô hình hoặc hướng mới trừ khi phát hiện lỗi làm kết quả
  không hợp lệ. Kết quả chính: PatchCore protocol v5, ngưỡng phân vị 95%: 17/36 ảnh NG, 12/140 cảnh báo giả (nhóm màu đã đăng ký).
"""

README_CORE = """
Gói lưu trữ phục vụ phản biện và bảo vệ - Nghiên cứu xây dựng hệ thống phát hiện bất thường trên bề mặt sản phẩm bằng thị giác máy tính
Lập ngày 30/11/2026. Bài báo v1.1 (rút gọn theo khung; cập nhật 30/11 theo D-209: vật liệu, cặp ảnh gần trùng, tác giả),
kết quả chính trên dữ liệu chính 217 ảnh (không có phiên S06). Mô hình patchcore_core chép từ gói archive_v1.1_20261128.

NỘI DUNG
  code/          Kho mã (repository.bundle: toàn bộ lịch sử git), HEAD.txt, uncommitted.diff, untracked/ (script chưa đưa vào
                 git, gồm toàn bộ mã của dữ liệu chính), working_tree/ (scripts, src, tests, configs, tools, uv.lock, pyproject.toml).
  environment/   pip_freeze.txt, system.json, nvidia_smi.txt.
  manifests/     Tệp kê khai (metadata_core.csv 217 ảnh, metadata_s06.csv 35 ảnh, MVTec AD tile), sổ đăng ký, ROI, bảng chia phần.
  models/        patchcore_core/ (5 mô hình chọn lồng đóng băng: dựng lại và chỉ lưu khi điểm, ngưỡng, quyết định trùng lần chạy chính),
                 prototype_run0/ (mô hình nguyên mẫu, lượt 0), efficientad_s/ (5 checkpoint trên dữ liệu chính), pretrained_backbones/.
  results/       internal_cv_core/ (cấu hình cố định A-E, chọn lồng, EfficientAD-S, định vị, nhánh S06, thử độ bền, phân tích,
                 bảng sinh tự động, kiểm chuẩn độc lập), các lần chạy cũ được bài trích dẫn làm bản ghi (theo phiên, đợt 252 ảnh,
                 thăm dò, vòng ngưỡng), MVTec AD tile, độ trễ, nguyên mẫu, kiểm tra rò rỉ dữ liệu (kể cả cặp gần trùng trên dữ liệu chính).
  paper/         MANUSCRIPT.md, Word v1.1 (bản làm việc và bản sạch), hình, báo cáo tuần 8-10, sổ tri thức, ghi chú đọc tài liệu.
  MANIFEST_SHA256.csv  Mã băm SHA-256 và kích thước của mọi tệp.

KIỂM TRA TOÀN VẸN
  python verify_archive.py    (trong thư mục này)

TÁI LẬP KẾT QUẢ CHÍNH (trên máy có ảnh gốc và môi trường theo uv.lock)
  1. git clone repository.bundle -b main; chép untracked/ vào kho (mã của dữ liệu chính chưa commit tại thời điểm lập gói).
  2. Đặt ảnh theo đường dẫn trong manifests/ (ảnh gốc KHÔNG nằm trong gói).
  3. bash runs/core_20261126.sh (cấu hình cố định, định vị, chọn lồng, nhánh S06, độ bền); bash runs/core_efficientad_20261126.sh.
  4. Kiểm chuẩn: scripts/verify_core_runs.py, verify_short_manuscript.py, check_manuscript_tables.py --layout short,
     check_core_data_tables.py --layout short (lệnh đầy đủ trong PROJECT_KNOWLEDGE D-202, D-206).

KHÔNG CÓ TRONG GÓI
  Ảnh thô và mặt nạ lỗi. Mã băm SHA-256 của ảnh có trong tệp kê khai.

KẾT QUẢ CHÍNH
  Chọn lồng PatchCore, nhóm màu đã đăng ký (136 OK, 21 NG): q95 8/21 ảnh NG, 9/136 cảnh báo giả (cận dưới Recall - FPR 0,005);
  q90 13/21 và 19/136 (0,136). Cấu hình cố định 256 x 256: PatchCore 3/21, PaDiM 2/21, EfficientAD-S 5/21, chưa tốt hơn
  cảnh báo ngẫu nhiên.
"""

VERIFY = '''
"""Check every file of the archive against MANIFEST_SHA256.csv. Run inside the archive folder: python verify_archive.py"""
import csv
import hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
bad = missing = n = 0
with (here / "MANIFEST_SHA256.csv").open(encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        n += 1
        p = here / row["path"]
        if not p.is_file():
            missing += 1
            print("MISSING", row["path"])
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        if h.hexdigest() != row["sha256"]:
            bad += 1
            print("CHANGED", row["path"])
print(f"{n} files listed, {missing} missing, {bad} changed ->", "OK" if not (missing or bad) else "NOT OK")
'''

EDITIONS = {
    "v1.0": {
        "folds": ("internal_cv_v3/20261113-run01", "internal_cv_v5/20261114-run01"),
        "prototype": "runs/prototype/20261115-model01",
        "efficientad": "runs/internal_cv_v3/20261116-efficientad01",
        "results": ("internal_cv_v3/20261113-run01", "internal_cv_v3/20261113-robustness01", "internal_cv_v3/20261113-localization01",
                    "internal_cv_v3/20261116-efficientad01", "internal_cv_v3/20261124-efficientad-localization01",
                    "internal_cv_v3/20261124-clean01", "internal_cv_v3/20261124-clean01-localization",
                    "internal_cv_v4/20261114-run01", "internal_cv_v5/20261114-run01", "internal_cv_v5/20261116-robustness01",
                    "internal_cv_v5/20261124-clean01", "internal_cv_v6/20261114-run01", "internal_cv_v3/explore_20261113",
                    "public_tile/20261124-clean-patchcore", "public_tile/20261124-clean-padim", "public_w4_cd/20261124-clean-cd",
                    "public_w4_cd/20261027-cd-run01", "figures_v5/20261115-fig01", "figures_v5/20261115-arch01", "prototype/20261115-replay01",
                    "prototype/20261116-replay02-cpu", "prototype/20261116-ui02", "latency_memory", "leakage_audit/20261124-audit01",
                    "verification_v1/20261125-verify03"),
        "logs": ("clean_rerun_20261124.sh", "clean_rerun_20261124.log", "compare_clean_20261124.sh", "archive_v5_models_20261125.log"),
        "paper": "V1.0",
        "readme": README,
    },
    "core": {
        "folds": ("internal_cv_core/20261126-nested01", "internal_cv_core/20261126-abcde01"),
        "prototype": "runs/prototype/20261126-model01",
        "efficientad": "runs/internal_cv_core/20261126-efficientad01",
        "results": ("internal_cv_core/20261126-abcde01", "internal_cv_core/20261126-foldsonly", "internal_cv_core/20261126-nested01",
                    "internal_cv_core/20261126-localization01", "internal_cv_core/20261126-s06branch01", "internal_cv_core/20261126-robustness-nested01",
                    "internal_cv_core/20261126-robustness-abcde01", "internal_cv_core/20261126-efficientad01",
                    "internal_cv_core/20261128-efficientad-localization01", "internal_cv_core/analysis_core_final.json",
                    "internal_cv_core/analysis_core_efficientad.json", "internal_cv_core/tables_20261128.txt", "internal_cv_core/verify_core_20261128.json",
                    "internal_cv_core/verify_short_20261128.json", "internal_cv_core/verify_short_20261130.json",
                    "internal_main_v2/20261107-run01", "internal_cv_v5/20261114-run01", "internal_cv_v4/20261114-run01", "internal_cv_v6/20261114-run01",
                    "internal_cv_v3/explore_20261113", "public_tile/20261124-clean-patchcore", "public_tile/20261124-clean-padim",
                    "prototype/20261126-replay01", "prototype/20261126-replay02-cpu", "prototype/20261126-ui01", "latency_memory",
                    "leakage_audit/20261124-audit01", "leakage_audit/20261128-core-pairs", "review_13_20261115/index.csv"),
        "logs": ("core_20261126.sh", "core_20261126.log", "core_efficientad_20261126.sh", "core_efficientad_20261126.log",
                 "proto_core_20261126.sh", "proto_core_20261126.log", "archive_core_models_20261128.log"),
        "paper": "V1.1",
        "readme": README_CORE,
    },
}

if __name__ == "__main__":
    main()
