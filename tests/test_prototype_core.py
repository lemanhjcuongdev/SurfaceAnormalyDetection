"""On-premise prototype (D-169): decision rule, store and HTTP API with a fake scorer; no model, no real images."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import prototype_core as core  # noqa: E402

MODEL = {"model_id": "fake-model", "thresholds": {"q90": 10.0, "q95": 20.0}, "registered_colours": ["bac_mo"],
         "known_colours": ["bac_mo", "do_ban_bong"], "unknown_colour": "chua_ghi_mau", "colour_scale": [0.0, 20.0],
         "input_size": [4, 6], "calibration_scores": [1.0, 2.0]}


def jpeg_bytes(value: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (12, 8), (value, value, value)).save(buffer, format="JPEG")
    return buffer.getvalue()


def fake_scorer(body: bytes) -> dict:
    try:
        image = Image.open(io.BytesIO(body)).convert("RGB")
    except OSError as exc:
        raise ValueError(str(exc)) from exc
    level = float(np.asarray(image)[0, 0, 0])            # brighter image -> higher score
    grid = np.full((4, 6), level / 10.0, dtype=np.float32)
    return {"score": level / 10.0, "grid": grid, "view": image.resize((6, 4)),
            "timings": {"decode_preprocess_ms": 1.0, "inference_ms": 2.0}}


class DecisionTests(unittest.TestCase):
    def test_four_states_and_boundaries(self) -> None:
        reg = {"bac_mo"}
        self.assertEqual(core.decide(10.0, 10.0, 20.0, "bac_mo", reg), "ok")        # equal to q90 is still OK
        self.assertEqual(core.decide(10.1, 10.0, 20.0, "bac_mo", reg), "review")
        self.assertEqual(core.decide(20.0, 10.0, 20.0, "bac_mo", reg), "review")    # equal to q95 is not an alert
        self.assertEqual(core.decide(20.1, 10.0, 20.0, "bac_mo", reg), "alert")
        self.assertEqual(core.decide(99.0, 10.0, 20.0, "do_ban_bong", reg), "manual")

    def test_top_k_mean(self) -> None:
        self.assertAlmostEqual(core.top_k_mean(np.asarray([[1.0, 5.0], [3.0, 4.0]]), 2), 4.5)

    def test_image_score_matches_the_experiment_code(self) -> None:
        from run_internal_cv_v5 import aggregate

        grid = np.random.default_rng(3).normal(size=(42, 64)) ** 2
        for how in ("max", "top10", "top30", "p99", "p95"):
            self.assertEqual(core.image_score(grid, how), aggregate(grid, how))
        with self.assertRaises(ValueError):
            core.image_score(grid, "median")


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "static").mkdir()
        (root / "static" / "index.html").write_text("<html>ui</html>", encoding="utf-8")
        self.store = core.Store(root / "log.sqlite")
        handler = core.make_handler(fake_scorer, self.store, MODEL, root / "files", root / "static")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.store.close()
        self.tmp.cleanup()

    def call(self, path: str, data: bytes | None = None):
        request = urllib.request.Request(self.base + path, data=data, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read()
            return json.loads(body) if "json" in response.headers["Content-Type"] else body

    def status(self, path: str, data: bytes | None = None) -> int:
        try:
            self.call(path, data)
        except urllib.error.HTTPError as exc:
            return exc.code
        return 200

    def test_health_model_and_ui(self) -> None:
        self.assertEqual(self.call("/api/health")["status"], "ok")
        self.assertNotIn("calibration_scores", self.call("/api/model"))
        self.assertEqual(self.call("/"), b"<html>ui</html>")

    def test_inspect_decides_logs_and_serves_files(self) -> None:
        low = self.call("/api/inspect?colour=bac_mo&operator=a&file_name=x.jpg", jpeg_bytes(50))
        high = self.call("/api/inspect?colour=bac_mo&operator=a", jpeg_bytes(250))
        other = self.call("/api/inspect?colour=do_ban_bong&operator=a", jpeg_bytes(250))
        self.assertEqual([low["decision"], high["decision"], other["decision"]], ["ok", "alert", "manual"])
        self.assertEqual(len(low["image_sha256"]), 64)
        self.assertIn("server_total_ms", low["timings"])
        self.assertTrue(self.call("/files/" + low["overlay_file"]).startswith(b"\x89PNG"))
        stored = self.call("/api/inspections/" + low["id"])
        self.assertEqual((stored["file_name"], stored["registered"], stored["model_id"]), ("x.jpg", True, "fake-model"))
        self.assertEqual(len(self.call("/api/inspections")), 3)

    def test_confirmation_is_recorded(self) -> None:
        record = self.call("/api/inspect?colour=bac_mo&operator=a", jpeg_bytes(50))
        body = json.dumps({"verdict": "NG", "operator": "b", "note": "vết xước"}).encode("utf-8")
        self.call(f"/api/inspections/{record['id']}/confirm", body)
        confirmations = self.call("/api/inspections/" + record["id"])["confirmations"]
        self.assertEqual([(c["verdict"], c["operator"], c["note"]) for c in confirmations], [("NG", "b", "vết xước")])

    def test_invalid_requests_are_rejected(self) -> None:
        self.assertEqual(self.status("/api/inspect?colour=mau_la", jpeg_bytes(50)), 400)       # unknown colour code
        self.assertEqual(self.status("/api/inspect?colour=bac_mo", b"not an image"), 400)
        self.assertEqual(self.status("/api/inspections/missing"), 404)
        self.assertEqual(self.status("/api/inspections/missing/confirm", b'{"verdict": "OK"}'), 404)
        record = self.call("/api/inspect?colour=bac_mo", jpeg_bytes(50))
        self.assertEqual(self.status(f"/api/inspections/{record['id']}/confirm", b'{"verdict": "maybe"}'), 400)
        self.assertEqual(self.status("/files/..%2Flog.sqlite"), 404)                             # no path traversal
        self.assertEqual(self.status("/nothing"), 404)


if __name__ == "__main__":
    unittest.main()
