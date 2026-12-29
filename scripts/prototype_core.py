"""On-premise inspection prototype (D-169): decision rule, traceability store and HTTP API.

Standard library only (http.server, sqlite3) plus NumPy/Pillow, so the service adds no dependency and makes no
outbound call. The scorer is injected: the real one wraps PatchCore (serve_prototype.py), tests use a fake.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

MAX_BODY_BYTES = 40 * 1024 * 1024
DECISION_LABELS = {
    "manual": "Chuyển người kiểm tra (nhóm màu chưa đăng ký)",
    "ok": "Đạt",
    "review": "Cần xem lại",
    "alert": "Cảnh báo NG",
}
VERDICTS = {"OK", "NG"}


# --------------------------------------------------------------------------- pure helpers (unit tested)
def decide(score: float, q90: float, q95: float, colour: str, registered: set[str] | list[str]) -> str:
    """Four states of D-169. An unregistered colour group is never decided automatically."""
    if colour not in registered:
        return "manual"
    if score > q95:
        return "alert"
    if score > q90:
        return "review"
    return "ok"


def top_k_mean(grid: np.ndarray, k: int) -> float:
    """Image score of the prototype: mean of the k highest cells of the patch-score grid."""
    flat = np.sort(np.asarray(grid, dtype=np.float64).ravel())[::-1]
    return float(flat[:k].mean())


def image_score(grid: np.ndarray, aggregation: str) -> float:
    """Image score from the patch-score grid: "max", the mean of the k highest cells ("topK") or a percentile ("pQ")."""
    flat = np.sort(np.asarray(grid, dtype=np.float64).ravel())[::-1]
    if aggregation == "max":
        return float(flat[0])
    if aggregation.startswith("top"):
        return float(flat[: int(aggregation[3:])].mean())
    if aggregation.startswith("p"):
        return float(np.percentile(flat, float(aggregation[1:])))
    raise ValueError(aggregation)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def new_inspection_id(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def overlay(view, grid: np.ndarray, lo: float, hi: float):
    """ROI view blended with the patch grid (fixed colour scale lo..hi); hottest cell outlined in white."""
    from matplotlib import colormaps
    from PIL import Image, ImageDraw

    size = view.size
    norm = np.clip((np.asarray(grid, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    rgba = (colormaps["jet"](norm) * 255).astype(np.uint8)
    rgba[..., 3] = 140
    heat = Image.fromarray(rgba, "RGBA").resize(size, Image.Resampling.BILINEAR)
    out = Image.alpha_composite(view.convert("RGBA"), heat)
    r, c = np.unravel_index(int(np.argmax(grid)), grid.shape)
    cw, ch = size[0] / grid.shape[1], size[1] / grid.shape[0]
    ImageDraw.Draw(out).rectangle([c * cw - 2, r * ch - 2, (c + 1) * cw + 2, (r + 1) * ch + 2],
                                  outline=(255, 255, 255, 255), width=2)
    return out.convert("RGB")


# --------------------------------------------------------------------------- traceability store
class Store:
    """SQLite log of inspections and operator confirmations; one connection guarded by a lock."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS inspections (id TEXT PRIMARY KEY, created_at TEXT, tag TEXT, file_name TEXT,"
                " image_sha256 TEXT, colour TEXT, registered INTEGER, operator TEXT, score REAL, q90 REAL, q95 REAL,"
                " decision TEXT, model_id TEXT, timings TEXT, view_file TEXT, overlay_file TEXT)")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS confirmations (inspection_id TEXT, confirmed_at TEXT, operator TEXT,"
                " verdict TEXT, note TEXT)")

    def add(self, record: dict[str, Any]) -> None:
        row = dict(record)
        row["timings"] = json.dumps(row["timings"])
        row["registered"] = int(bool(row["registered"]))
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO inspections VALUES (:id, :created_at, :tag, :file_name, :image_sha256, :colour, :registered,"
                " :operator, :score, :q90, :q95, :decision, :model_id, :timings, :view_file, :overlay_file)", row)

    def confirm(self, inspection_id: str, operator: str, verdict: str, note: str) -> dict[str, Any]:
        entry = {"inspection_id": inspection_id, "confirmed_at": datetime.now(timezone.utc).isoformat(),
                 "operator": operator, "verdict": verdict, "note": note}
        with self._lock, self._db:
            self._db.execute("INSERT INTO confirmations VALUES (:inspection_id, :confirmed_at, :operator, :verdict, :note)", entry)
        return entry

    def _inflate(self, row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["timings"] = json.loads(out["timings"])
        out["registered"] = bool(out["registered"])
        out["decision_label"] = DECISION_LABELS[out["decision"]]
        conf = self._db.execute("SELECT confirmed_at, operator, verdict, note FROM confirmations WHERE inspection_id = ?"
                                " ORDER BY confirmed_at", (out["id"],)).fetchall()
        out["confirmations"] = [dict(c) for c in conf]
        return out

    def get(self, inspection_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
            return self._inflate(row) if row else None

    def list(self, limit: int = 50, tag: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if tag is None:
                rows = self._db.execute("SELECT * FROM inspections ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = self._db.execute("SELECT * FROM inspections WHERE tag = ? ORDER BY created_at DESC LIMIT ?",
                                        (tag, limit)).fetchall()
            return [self._inflate(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()


# --------------------------------------------------------------------------- HTTP API
def make_handler(scorer: Callable[[bytes], dict[str, Any]], store: Store, model: dict[str, Any], files_dir: Path,
                 static_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Request handler bound to one scorer, store and model description.

    scorer(image_bytes) -> {"score": float, "grid": ndarray, "view": PIL image, "timings": {"decode_preprocess_ms",
    "inference_ms"}}; it raises ValueError for an unreadable image.
    """
    files_dir.mkdir(parents=True, exist_ok=True)
    score_lock = threading.Lock()
    registered = set(model["registered_colours"])
    known = set(model["known_colours"]) | {model["unknown_colour"]}

    class Handler(BaseHTTPRequestHandler):
        server_version = "IADPrototype/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep the console quiet; the store is the log
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            if not parts:
                page = static_dir / "index.html"
                return self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            if parts == ["api", "health"]:
                return self._json(200, {"status": "ok", "model_id": model["model_id"]})
            if parts == ["api", "model"]:
                return self._json(200, {k: v for k, v in model.items() if k != "calibration_scores"})
            if parts == ["api", "inspections"]:
                query = parse_qs(url.query)
                limit = min(int(query.get("limit", ["50"])[0]), 500)
                return self._json(200, store.list(limit, query.get("tag", [None])[0]))
            if len(parts) == 3 and parts[:2] == ["api", "inspections"]:
                record = store.get(parts[2])
                return self._json(200, record) if record else self._error(404, "Không tìm thấy lượt kiểm tra")
            if len(parts) == 2 and parts[0] == "files":
                name = Path(parts[1]).name
                target = files_dir / name
                if name != parts[1] or target.suffix.lower() not in {".png", ".jpg"} or not target.is_file():
                    return self._error(404, "Không tìm thấy tệp")
                return self._send(200, target.read_bytes(), "image/png" if target.suffix.lower() == ".png" else "image/jpeg")
            return self._error(404, "Không có đường dẫn này")

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                return self._error(400, "Thiếu nội dung hoặc nội dung quá lớn")
            body = self.rfile.read(length)
            if parts == ["api", "inspect"]:
                return self._inspect(parse_qs(url.query), body)
            if len(parts) == 4 and parts[:2] == ["api", "inspections"] and parts[3] == "confirm":
                return self._confirm(parts[2], body)
            return self._error(404, "Không có đường dẫn này")

        def _inspect(self, query: dict[str, list[str]], body: bytes) -> None:
            started = time.perf_counter()
            colour = query.get("colour", [""])[0]
            if colour not in known:
                return self._error(400, "Nhóm màu không hợp lệ")
            try:
                with score_lock:
                    result = scorer(body)
            except ValueError as exc:
                return self._error(400, f"Không đọc được ảnh: {exc}")
            inspection_id = new_inspection_id()
            t_render = time.perf_counter()
            view_file, overlay_file = f"{inspection_id}_view.jpg", f"{inspection_id}_overlay.png"
            result["view"].save(files_dir / view_file, quality=88)
            overlay(result["view"], result["grid"], model["colour_scale"][0], model["colour_scale"][1]).save(files_dir / overlay_file)
            t_store = time.perf_counter()
            q90, q95 = model["thresholds"]["q90"], model["thresholds"]["q95"]
            record = {
                "id": inspection_id, "created_at": datetime.now(timezone.utc).isoformat(),
                "tag": query.get("tag", ["manual"])[0], "file_name": Path(query.get("file_name", [""])[0]).name,
                "image_sha256": hashlib.sha256(body).hexdigest(), "colour": colour, "registered": colour in registered,
                "operator": query.get("operator", [""])[0], "score": float(result["score"]), "q90": q90, "q95": q95,
                "decision": decide(float(result["score"]), q90, q95, colour, registered), "model_id": model["model_id"],
                "view_file": view_file, "overlay_file": overlay_file,
                "timings": {**result["timings"], "render_save_ms": (t_store - t_render) * 1000.0},
            }
            record["timings"]["server_total_ms"] = (time.perf_counter() - started) * 1000.0
            store.add(record)
            record["timings"]["server_total_with_log_ms"] = (time.perf_counter() - started) * 1000.0
            record["decision_label"] = DECISION_LABELS[record["decision"]]
            record["confirmations"] = []
            self._json(200, record)

        def _confirm(self, inspection_id: str, body: bytes) -> None:
            if store.get(inspection_id) is None:
                return self._error(404, "Không tìm thấy lượt kiểm tra")
            try:
                payload = json.loads(body.decode("utf-8"))
                verdict = str(payload["verdict"])
            except (ValueError, KeyError):
                return self._error(400, "Nội dung xác nhận không hợp lệ")
            if verdict not in VERDICTS:
                return self._error(400, "Kết luận phải là OK hoặc NG")
            entry = store.confirm(inspection_id, str(payload.get("operator", ""))[:80], verdict, str(payload.get("note", ""))[:500])
            self._json(200, entry)

    return Handler
