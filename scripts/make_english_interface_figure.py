"""English version of Figure 7.2: the real prototype interface, same screen and same record as the Vietnamese figure,
only the words change (D-242).

The page is served from a copy of the stored run (no scoring, no model loaded). Headless Chrome shows it with the same
synthetic camera file; the inspection request is answered with the stored record. The Vietnamese screen is captured
first and compared with the figure in the paper. Then the size of every element is fixed and each Vietnamese text is
replaced by its English text. The English figure is the Vietnamese figure of the paper with only the text areas taken
from the English screen, so every other pixel is the same. Both screens are also captured without text as a check.

usage: make_english_interface_figure.py --vi FIGURE_VI.png --out FIGURE_EN.png [--check-dir DIR]
needs: websocket-client, Pillow, numpy, matplotlib (uv run --no-project --with websocket-client ...)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import websocket
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prototype_core import Store, make_handler  # noqa: E402

RUN = ROOT / "runs/prototype/20261126-ui01"
MODEL = ROOT / "runs/prototype/20261126-model01/model.json"
RECORD = "20261125-194156-d0b973"
SHOWN_TOTAL_MS = 1570  # total shown in the Vietnamese figure (measured after the log was written, so not in the database)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
VIEWPORT, CROP = (1184, 1749), (0, 0, 1166, 1712)

TEXTS = {
    "Kiểm tra bề mặt sơn — nguyên mẫu chạy tại chỗ": "Painted-surface inspection: on-premise prototype",
    "Mô hình run0-R512-p99-a43ff924 · PatchCore 336 × 512 · chạy trên máy này (cpu), không gửi dữ liệu ra ngoài":
        "Model run0-R512-p99-a43ff924 · PatchCore 336 × 512 · runs on this computer (cpu), no data sent outside",
    "1. Ảnh cần kiểm tra": "1. Image to inspect",
    "Camera trực tiếp": "Live camera",
    "Tệp ảnh": "File",
    "Người kiểm tra": "Inspector",
    "Nhóm màu của chi tiết": "Color group of the part",
    "bạc mờ": "matte silver",
    "mặc định": "default",
    "Tắt camera": "Stop camera",
    "Kiểm tra ngay": "Inspect now",
    "Ghi nền trống": "Empty scene",
    "Tự kiểm tra khi vật mẫu đứng yên": "Auto-inspect a still specimen",
    "Đã kiểm tra — chờ vật mẫu tiếp theo": "Inspected; waiting for next specimen",
    "Cố định camera, đưa bề mặt cần kiểm tra vào khung trắng và giữ yên; hệ thống tự chụp phần trong khung và chấm điểm. "
    "Bấm “Ghi nền trống” khi chưa có vật mẫu để hệ thống bỏ qua khung hình trống. Mô hình hiện tại được dựng từ ảnh chụp "
    "bằng điện thoại ở thiết lập khảo sát; với camera khác, điểm và ngưỡng chưa được hiệu chuẩn.":
        "Fix the camera and hold the surface still inside the white frame; the system captures and scores that area. Press "
        "“Empty scene” with no specimen present so that empty frames are skipped. The current model was built from phone "
        "images taken in the survey setup; scores and thresholds are not calibrated for other cameras.",
    "Xong. Hãy xem bản đồ và xác nhận.": "Done. Please view the map and confirm.",
    "2. Kết quả": "2. Result",
    "Cảnh báo NG": "NG alert",
    "xem lại 36,1": "review 36.1",
    "cảnh báo 37,4": "alert 37.4",
    "Vùng kiểm tra (ROI) như mô hình nhìn thấy": "Inspected region (ROI) as seen by the model",
    "Bản đồ vùng nghi ngờ; ô khác ảnh đạt nhiều nhất có viền trắng":
        "Map of suspicious regions; the cell most different from OK images has a white outline",
    "Điểm bất thường": "Anomaly score",
    "65,5": "65.5",
    "Ngưỡng xem lại / cảnh báo": "Review / alert threshold",
    "36,1 / 37,4": "36.1 / 37.4",
    "Nhóm màu": "Color group",
    "bạc mờ (đã đăng ký)": "matte silver (enrolled)",
    "Nguồn ảnh": "Image source",
    "camera trực tiếp · camera-20261125194155.jpg": "live camera · camera-20261125194155.jpg",
    "Mã lượt kiểm tra": "Inspection ID",
    "Mã băm ảnh (SHA-256)": "Image hash (SHA-256)",
    "Mô hình": "Model",
    "thu": "test",  # operator code typed for the trial run: “thử”
    "Thời gian xử lý": "Processing time",
    "1.570 ms (suy luận 1.482 ms)": "1,570 ms (inference 1,482 ms)",
    "3. Xác nhận của người kiểm tra": "3. Confirmation by the inspector",
    "Ghi chú": "Note",
    "Xác nhận OK": "Confirm OK",
    "Xác nhận NG": "Confirm NG",
    "Chưa có xác nhận.": "Not confirmed yet.",
    "Nhật ký gần đây": "Recent log",
    "Ví dụ: vết xước góc trái": "Example: scratch in the left corner",
}

ANSWER_WITH_RECORD = """
(() => { const real = window.fetch;
  window.fetch = async (path, options) => {
    if (options && options.method === "POST" && String(path).startsWith("/api/inspect?")) {
      const r = await (await real("/api/inspections/%s")).json();
      r.timings.server_total_with_log_ms = %d;
      return new Response(JSON.stringify(r), {status: 200, headers: {"Content-Type": "application/json"}});
    }
    return real(path, options);
  }; })();
""" % (RECORD, SHOWN_TOTAL_MS)

FREEZE = """
(() => { clearInterval(timer); $("video").pause();
  const all = [...document.querySelectorAll("header, header *, main, main *")].filter(e =>
    !["OPTION", "TBODY", "THEAD", "TR", "TD", "TH", "TABLE", "VIDEO", "IMG", "A"].includes(e.tagName) && e.offsetParent);
  const size = all.map(e => { const s = getComputedStyle(e); return [e, s.width, s.height, s.display]; });
  for (const [e, w, h, d] of size) {
    if (d === "inline") continue;
    e.style.width = w; e.style.height = h; e.style.flex = "none"; e.style.minWidth = "0";
  }
  for (const e of document.querySelectorAll(".scale span, .badge, .state")) { e.style.textAlign = "center"; }
  for (const e of document.querySelectorAll("button")) { e.style.whiteSpace = "nowrap"; e.style.paddingLeft = e.style.paddingRight = "0"; }
  document.activeElement && document.activeElement.blur();
  return size.length; })()
"""

TRANSLATE = """
(() => { const T = %s, missing = [], vn = /[^\\u0000-\\u024f\\u2010-\\u2027\\u00b7\\u00d7\\u2264]|[\\u00c0-\\u00d6\\u00d8-\\u00f6\\u00f8-\\u01b0\\u1ea0-\\u1ef9]/;
  const used = new Set();
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const nodes = []; while (walk.nextNode()) nodes.push(walk.currentNode);
  for (const n of nodes) {
    const p = n.parentElement; if (!p || ["SCRIPT", "STYLE"].includes(p.tagName)) continue;
    const t = n.textContent.replace(/\\s+/g, " ").trim(); if (!t) continue;
    if (T[t] !== undefined) { n.textContent = T[t]; used.add(t); }
    else if (!p.offsetParent || p.getBoundingClientRect().top > %d) continue;   // hidden, or below the picture
    else if (p.tagName === "OPTION" && !p.selected) continue;   // options of a closed list are not shown
    else if (vn.test(t)) missing.push(t);
  }
  for (const e of document.querySelectorAll("input")) {
    if (T[e.value] !== undefined) { used.add(e.value); e.value = T[e.value]; }
    if (T[e.placeholder] !== undefined) { used.add(e.placeholder); e.placeholder = T[e.placeholder]; }
  }
  const overflow = [];
  for (const e of document.querySelectorAll("header *, main *")) {
    if (!e.offsetParent || ["TD", "TH", "TR", "TABLE", "TBODY", "THEAD", "SELECT"].includes(e.tagName) || e.closest(".wrap")) continue;
    if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0) overflow.push(["width", e.tagName, e.textContent.slice(0, 60), e.scrollWidth, e.clientWidth]);
    if (e.scrollHeight > e.clientHeight + 1 && e.clientHeight > 0) overflow.push(["height", e.tagName, e.textContent.slice(0, 60), e.scrollHeight, e.clientHeight]);
  }
  return JSON.stringify({missing, unused: Object.keys(T).filter(k => !used.has(k)), overflow}); })()
""" % (json.dumps(TEXTS, ensure_ascii=False), CROP[3])

TEXT_BOXES = """
(() => { const out = [], add = r => { if (r.width && r.height) out.push([r.left, r.top, r.right, r.bottom]); };
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) { const n = walk.currentNode, p = n.parentElement;
    if (!p || !p.offsetParent || ["SCRIPT", "STYLE", "OPTION"].includes(p.tagName) || !n.textContent.trim()) continue;
    const range = document.createRange(); range.selectNodeContents(n); for (const r of range.getClientRects()) add(r); }
  for (const e of document.querySelectorAll("input:not([type=checkbox]), select")) { if (!e.offsetParent) continue;
    const r = e.getBoundingClientRect(); add({left: r.left + 4, top: r.top + 4, right: r.right - (e.tagName === "SELECT" ? 18 : 4),
      bottom: r.bottom - 4, width: r.width, height: r.height}); }
  return JSON.stringify(out); })()
"""

HIDE_TEXT = """
(() => { const s = document.createElement("style");
  s.id = "hideText"; s.textContent = "* { color: transparent !important; text-shadow: none !important; } ::placeholder { color: transparent !important; }";
  document.head.append(s); return true; })()
"""
SHOW_TEXT = "document.getElementById('hideText').remove()"


class Page:
    def __init__(self, port: int) -> None:
        for _ in range(60):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2).read())
                page = next(t for t in targets if t["type"] == "page")
                break
            except (OSError, StopIteration):
                time.sleep(0.3)
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=60)
        self.count = 0

    def call(self, method: str, **params):
        self.count += 1
        self.ws.send(json.dumps({"id": self.count, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get("id") == self.count:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})

    def js(self, expression: str):
        result = self.call("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    def shot(self) -> Image.Image:
        time.sleep(0.4)
        data = base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"])
        return Image.open(io.BytesIO(data)).convert("RGB").crop(CROP)


def serve(data_dir: Path) -> tuple[ThreadingHTTPServer, Store]:
    description = json.loads(MODEL.read_text(encoding="utf-8"))
    description["device"] = "cpu"
    store = Store(data_dir / "inspections.sqlite")

    def no_scoring(_: bytes):
        raise ValueError("scoring is disabled")

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(no_scoring, store, description, data_dir / "files",
                                                                ROOT / "scripts" / "prototype_static"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, store


def different(a: Image.Image, b: Image.Image) -> dict:
    x, y = np.asarray(a).astype(int), np.asarray(b).astype(int)
    if x.shape != y.shape:
        return {"shape": [x.shape, y.shape]}
    d = np.abs(x - y).max(axis=2)
    rows, cols = np.nonzero(d > 0)
    box = [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())] if rows.size else None
    return {"pixels": int(rows.size), "max_difference": int(d.max()), "box": box}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vi", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-dir", type=Path, default=None)
    parser.add_argument("--port", type=int, default=9347)
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="figure7_2_"))
    check = args.check_dir or work
    check.mkdir(parents=True, exist_ok=True)
    shutil.copytree(RUN / "data", work / "data")
    server, store = serve(work / "data")
    url = f"http://127.0.0.1:{server.server_address[1]}/?camera=1&colour=bac_mo&operator=thu"
    chrome = subprocess.Popen(
        [CHROME, "--headless=new", "--disable-gpu", f"--remote-debugging-port={args.port}", "--remote-allow-origins=*",
         f"--user-data-dir={work / 'profile'}", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
         f"--use-file-for-fake-video-capture={RUN / 'fake.mjpeg'}", "--lang=vi", "--window-size=1200,1836", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        page = Page(args.port)
        page.call("Page.enable")
        page.call("Emulation.setDeviceMetricsOverride", width=VIEWPORT[0], height=VIEWPORT[1], deviceScaleFactor=1, mobile=False)
        page.call("Page.addScriptToEvaluateOnNewDocument", source=ANSWER_WITH_RECORD)
        page.call("Page.navigate", url=url)
        for _ in range(60):
            time.sleep(0.5)
            if (page.js("document.getElementById('camState')?.textContent") or "").startswith("Đã kiểm tra"):
                break
        else:
            raise RuntimeError("the inspection did not finish: " + str(page.js("document.body.innerText"))[:800])
        time.sleep(1.5)
        vi = page.shot()
        page.js(FREEZE)
        vi_frozen = page.shot()
        boxes = json.loads(page.js(TEXT_BOXES))
        page.js(HIDE_TEXT)
        vi_plain = page.shot()
        page.js(SHOW_TEXT)
        text = json.loads(page.js(TRANSLATE))
        en = page.shot()
        boxes += json.loads(page.js(TEXT_BOXES))
        page.js(HIDE_TEXT)
        en_plain = page.shot()
        page.ws.close()
    finally:
        chrome.terminate()
        server.shutdown()
        store.close()
    for name, im in (("vi", vi), ("vi_frozen", vi_frozen), ("vi_plain", vi_plain), ("en", en), ("en_plain", en_plain)):
        im.save(check / f"figure7_2_{name}.png")
    paper = Image.open(args.vi).convert("RGB")
    mask = np.zeros((paper.height, paper.width), bool)
    for x0, y0, x1, y1 in boxes:
        mask[max(0, int(y0)):int(y1) + 1, max(0, int(x0) - 1):int(x1) + 2] = True
    figure = np.array(paper)
    figure[mask] = np.asarray(en)[mask]
    Image.fromarray(figure).save(args.out)
    plain = np.abs(np.asarray(vi_plain).astype(int) - np.asarray(en_plain).astype(int)).max(axis=2)
    left_over = np.abs(np.asarray(en).astype(int) - figure.astype(int)).max(axis=2)
    report = {"vi_screen_vs_paper_figure": different(vi, paper), "freeze_vs_vi": different(vi, vi_frozen),
              "without_text_en_vs_vi": different(vi_plain, en_plain), "same_inside_text_areas": int((plain[mask] > 0).sum()),
              "english_screen_vs_figure": {"pixels": int((left_over > 0).sum()), "max_difference": int(left_over.max())},
              "size": paper.size, **text}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    ok = not text["missing"] and report["vi_screen_vs_paper_figure"].get("pixels") == 0 and report["same_inside_text_areas"] == 0
    print("OK" if ok else "CHECK")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
