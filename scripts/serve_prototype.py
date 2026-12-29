"""Serve the on-premise inspection prototype (D-169) on this machine only.

Loads the frozen model built by build_prototype_model.py and starts the HTTP API and the one-page UI.
Listens on 127.0.0.1 by default and makes no outbound connection.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from prototype_core import Store, image_score, make_handler


def load_scorer(model_dir: Path, description: dict, device_name: str = "auto"):
    """Real scorer: bytes -> EXIF rotation, ROI crop, resize, PatchCore patch grid, image score by the model's aggregation."""
    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    from PIL import Image, ImageOps, UnidentifiedImageError

    from explore_cv_v3_variants import score_image
    from run_internal_experiment import to_tensor

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name)
    model = PatchcoreModel(backbone=description["backbone"], layers=description["layers"], pre_trained=True,
                           num_neighbors=description["num_neighbors"]).to(device)
    model.memory_bank = torch.load(model_dir / "memory_bank.pt", map_location=device)
    size = tuple(description["input_size"])
    x, y, w, h = description["roi"]
    aggregation = description["aggregation"]

    def scorer(body: bytes) -> dict:
        started = time.perf_counter()
        try:
            with Image.open(io.BytesIO(body)) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(str(exc)) from exc
        view = rgb.crop((x, y, min(rgb.width, x + w), min(rgb.height, y + h)))
        tensor = to_tensor(view, size)
        prepared = time.perf_counter()
        _, _, grid = score_image(model, tensor, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        scored = time.perf_counter()
        return {"score": image_score(grid, aggregation), "grid": grid, "view": view.resize((size[1], size[0])),
                "timings": {"decode_preprocess_ms": (prepared - started) * 1000.0, "inference_ms": (scored - prepared) * 1000.0}}

    return scorer, str(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="SQLite log and result images (kept local)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    description = json.loads((args.model_dir / "model.json").read_text(encoding="utf-8"))
    scorer, device = load_scorer(args.model_dir, description, args.device)
    description["device"] = device
    store = Store(args.data_dir / "inspections.sqlite")
    handler = make_handler(scorer, store, description, args.data_dir / "files", ROOT / "scripts" / "prototype_static")
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"prototype {description['model_id']} on http://{args.host}:{args.port} ({device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()


if __name__ == "__main__":
    main()
