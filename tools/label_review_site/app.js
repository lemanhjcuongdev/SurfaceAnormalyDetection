"use strict";
(() => {
  const CFG = window.REVIEW_CONFIG || {};
  const offline = Array.isArray(window.OFFLINE_CODES);
  const KEY = offline ? "erx_local_v2_" + window.OFFLINE_SET : "surface_review_state_v1";
  const $ = (id) => document.getElementById(id);
  const TYPE_NAMES = { xuoc: "Vết xước", ban_dom: "Vết bẩn hoặc đốm", viet_ve: "Vết viết, vẽ", khac: "Lỗi khác" };
  const LABEL_NAMES = { OK: "Tốt", NG: "Có lỗi", UNSURE_IMAGE: "Không xem được" };

  let items = [], examples = [], order = [], idx = 0, part = "A", shownAt = 0;
  let current = null;          // answer being edited
  let state = load();

  // ------------------------------------------------------------------ storage
  function load() {
    try {
      const currentState = JSON.parse(localStorage.getItem(KEY));
      if (currentState || !offline || !window.OFFLINE_PREVIOUS) return currentState;
      // Never reuse a rating for a replacement crop. Leave the old session intact.
      const prior = JSON.parse(localStorage.getItem("erx_local_v2_" + window.OFFLINE_PREVIOUS));
      if (!prior || !prior.answers) return null;
      const active = new Set(window.OFFLINE_CODES);
      const keep = Object.entries(prior.answers).filter(([code]) => active.has(code));
      return {...prior, answers: Object.fromEntries(keep), sent: {}, done: {}};
    } catch (e) { return null; }
  }
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(state)); return true; }
    catch (e) { return false; }
  }
  function newState() {
    const id = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now());
    return { raterId: id, name: "", experience: "", startedAt: new Date().toISOString(), answers: {}, sent: {}, done: {} };
  }

  // ------------------------------------------------------------------ order (seeded per rater)
  function seedFrom(text) {
    let h = 2166136261;
    for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
    return h >>> 0;
  }
  function shuffled(list, seed) {
    let a = seed || 1;
    const rand = () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const out = list.slice();
    for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
    return out;
  }
  function buildOrder() {
    const s = seedFrom(state.raterId);
    const a = shuffled(items.filter((x) => x.part === "A").map((x) => x.code), s);
    const b = shuffled(items.filter((x) => x.part === "B").map((x) => x.code), s ^ 0x9e3779b9);
    return { A: a, B: b };
  }

  // ------------------------------------------------------------------ sending
  function payloadOf(code, kind) {
    const a = state.answers[code] || {};
    return JSON.stringify({
      v: CFG.version, kind: kind || "answer", rater_id: state.raterId, rater_name: state.name,
      experience: state.experience, code, part: a.part || "", label: a.label || "", types: (a.types || []).join("|"),
      certainty: a.certainty || "", x: a.x ?? "", y: a.y ?? "", note: a.note || "", view_ms: a.viewMs || "",
      answered_at: a.at || new Date().toISOString(), screen: `${window.innerWidth}x${window.innerHeight}`
    });
  }
  function canSend() { return !offline && Boolean(CFG.formAction && CFG.entryId); }
  async function send(payload) {
    if (!canSend()) return false;
    const body = new URLSearchParams(); body.append(CFG.entryId, payload);
    try { await fetch(CFG.formAction, { method: "POST", mode: "no-cors", body }); return true; }
    catch (e) { return false; }
  }
  async function sendAnswer(code) {
    const ok = await send(payloadOf(code));
    if (ok) { state.sent[code] = state.answers[code].at; save(); }
    status();
  }
  async function flush(all) {
    const codes = Object.keys(state.answers).filter((c) => all || state.sent[c] !== state.answers[c].at);
    for (const c of codes) await sendAnswer(c);
    status();
  }
  function status() {
    const n = Object.keys(state.answers).length;
    const sent = Object.keys(state.answers).filter((c) => state.sent[c] === state.answers[c].at).length;
    const msg = offline ? `Đã lưu ${n}/${items.length} ảnh trên máy. Tải CSV trước khi nghỉ.` : canSend()
      ? `Đã chấm ${n} ảnh; đã gửi ${sent}/${n} câu trả lời.`
      : `Đã chấm ${n} ảnh; câu trả lời đang lưu trên máy này (chưa bật gửi tự động, nhớ bấm “Tải kết quả”).`;
    $("footStatus").textContent = msg;
    if ($("sendStatus")) $("sendStatus").textContent = msg;
  }

  // ------------------------------------------------------------------ screens
  function show(id) {
    for (const s of ["intro", "rate", "done"]) $(s).hidden = s !== id;
    window.scrollTo(0, 0);
  }
  function intro() {
    $("raterName").value = state.name || "";
    $("raterExp").value = state.experience || "";
    const n = Object.keys(state.answers).length;
    $("startBtn").textContent = n ? `Làm tiếp (đã chấm ${n} ảnh)` : "Bắt đầu phần A";
    if (offline) {
      $("raterName").readOnly = $("raterExp").disabled = n > 0;
      $("startBtn").textContent = n ? "Tiếp tục (" + n + "/" + items.length + ")" : "Bắt đầu";
    }
    show("intro");
  }
  function startPart(p, at) {
    part = p;
    const list = order[p];
    idx = at ?? Math.max(0, list.findIndex((c) => !state.answers[c]));
    if (idx < 0 || idx >= list.length) idx = 0;
    if (list.every((c) => state.answers[c]) && at === undefined) return finish();
    show("rate");
    render();
  }
  function render() {
    const list = order[part];
    const code = list[idx];
    $("partLabel").textContent = part === "A" ? "Phần A (bắt buộc)" : "Phần B (không bắt buộc)";
    $("pos").textContent = `${idx + 1}/${list.length}`;
    const doneN = list.filter((c) => state.answers[c]).length;
    $("bar").style.width = `${(100 * doneN) / list.length}%`;
    const prev = state.answers[code];
    if (offline) $("partLabel").textContent = "Đã lưu " + doneN;
    current = prev ? JSON.parse(JSON.stringify(prev)) : { part, types: [] };
    $("loadNote").textContent = "Đang tải ảnh…";
    $("photo").onload = () => { $("loadNote").textContent = ""; shownAt = Date.now(); };
    if (offline) {
      $("saveBtn").disabled = true;
      $("photo").onerror = () => { $("loadNote").textContent = "Lỗi mở ảnh. Hãy kiểm tra thư mục images."; };
      $("photo").onload = () => {
        $("loadNote").textContent = ""; shownAt = Date.now(); $("saveBtn").disabled = false;
      };
    }
    $("photo").src = offline ? `images/${code}.png` : `img/${code}.jpg`;
    $("viewer").classList.remove("zoom"); $("zoomBtn").textContent = "Phóng to";
    $("viewer").scrollTo(0, 0);
    paintForm();
    $("prevBtn").disabled = idx === 0;
    $("formWarn").textContent = "";
  }
  function paintForm() {
    document.querySelectorAll(".choice").forEach((b) => b.classList.toggle("on", b.dataset.label === current.label));
    document.querySelectorAll(".cert").forEach((b) => b.classList.toggle("on", String(current.certainty) === b.dataset.cert));
    $("typeBox").hidden = current.label !== "NG";
    document.querySelectorAll("#typeBox input").forEach((c) => { c.checked = (current.types || []).includes(c.value); });
    $("note").value = current.note || "";
    const m = $("marker");
    if (current.x !== undefined && current.x !== "" && current.x !== null) {
      m.hidden = false; m.style.left = `${current.x * 100}%`; m.style.top = `${current.y * 100}%`;
    } else { m.hidden = true; }
  }
  function commit() {
    current.types = [...document.querySelectorAll("#typeBox input:checked")].map((c) => c.value);
    current.note = $("note").value.trim();
    if (offline && !current.label) return "Chọn Tốt, Có lỗi hoặc Không chắc.";
    if (offline && !current.note) return "Ghi lý do và vị trí quan sát.";
    if (!current.label) return "Hãy chọn Tốt, Có lỗi hoặc Không xem được.";
    if (current.label === "NG" && !current.types.length) return "Hãy chọn ít nhất một loại lỗi.";
    if (current.label !== "UNSURE_IMAGE" && !current.certainty) return "Hãy chọn mức chắc chắn.";
    if (current.label !== "NG") { current.types = []; current.x = ""; current.y = ""; }
    const code = order[part][idx];
    const prev = state.answers[code];
    const viewMs = (prev && prev.viewMs ? prev.viewMs : 0) + (shownAt ? Date.now() - shownAt : 0);
    state.answers[code] = Object.assign({}, current, { part, at: new Date().toISOString(), viewMs, orderIndex: idx });
    if (!save() && offline) {
      $("footStatus").textContent = "Trình duyệt không lưu được. Tải CSV ngay trước khi đóng.";
      return "Không lưu được trên máy. Hãy tải CSV.";
    }
    sendAnswer(code);
    return "";
  }
  function finish() {
    const list = order[part];
    const remaining = list.filter((c) => !state.answers[c]).length;
    if (remaining) { idx = list.findIndex((c) => !state.answers[c]); return render(); }
    if (!state.done[part]) { state.done[part] = new Date().toISOString(); save(); send(payloadOf("", `done_${part}`)); }
    $("doneTitle").textContent = part === "A" ? "Đã xong phần A. Cảm ơn bạn!" : "Đã xong cả phần B. Cảm ơn bạn rất nhiều!";
    $("doneText").textContent = part === "A"
      ? "Phần bắt buộc đã xong. Nếu còn thời gian, bạn có thể làm thêm phần B."
      : "Bạn đã chấm toàn bộ ảnh.";
    $("moreBtn").hidden = part !== "A" || order.B.every((c) => state.answers[c]);
    status();
    if (offline) {
      $("doneTitle").textContent = "Đã chấm đủ " + items.length + " ảnh";
      $("doneText").textContent = "Tải tệp CSV và giữ nguyên bản vừa xuất.";
    }
    show("done");
    flush(false);
  }

  // ------------------------------------------------------------------ export
  function rows() {
    if (offline) {
      const esc = v => '"' + String(v ?? "").replace(/^(\s*[=+@-])/, "'$1").replaceAll('"', '""') + '"';
      const lines = ["rater_id,code,label,defect_type,reason,completed_at,role,certainty,x,y,view_ms,order_index"];
      for (const [code,a] of Object.entries(state.answers)) {
        lines.push([state.name,code,a.label==="UNSURE_IMAGE"?"uncertain":a.label,
          a.types.map(t=>TYPE_NAMES[t]).join("|"),a.note,a.at,state.experience,a.certainty,
          a.x,a.y,a.viewMs,a.orderIndex].map(esc).join(","));
      }
      return lines.join("\r\n");
    }
    const head = ["rater_id", "rater_name", "experience", "code", "part", "label", "types", "certainty", "x", "y",
                  "note", "view_ms", "answered_at", "order_index"];
    const esc = (v) => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    const lines = [head.join(",")];
    for (const [code, a] of Object.entries(state.answers)) {
      lines.push([state.raterId, state.name, state.experience, code, a.part, a.label, (a.types || []).join("|"),
                  a.certainty, a.x, a.y, a.note, a.viewMs, a.at, a.orderIndex].map(esc).join(","));
    }
    return lines.join("\n");
  }
  function download() {
    const blob = new Blob(["﻿" + rows()], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    const who = (state.name || "nguoi_danh_gia").normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^\w]+/g, "_");
    a.href = URL.createObjectURL(blob); a.download = `danh_gia_${who}_${new Date().toISOString().slice(0, 10)}.csv`;
    if (offline) a.download = "QC_" + who + (window.OFFLINE_PREVIOUS ? "_v2_" : "_") + Object.keys(state.answers).length + ".csv";
    document.body.appendChild(a); a.click(); a.remove();
  }

  // ------------------------------------------------------------------ events
  function wire() {
    if (offline) {
      $("resetBtn").hidden = true;
      $("partial").onclick = download;
      $("raterName").maxLength = 25;
    }
    $("startBtn").onclick = () => {
      const name = $("raterName").value.trim(), exp = $("raterExp").value;
      if (offline && (!/^[a-zA-Z0-9_-]{2,25}$/.test(name) || !exp)) {
        $("introNote").textContent = "Nhập mã ngắn không dấu, ví dụ TG01, rồi chọn vai trò."; return;
      }
      if (!name || !exp) { $("introNote").textContent = "Hãy nhập tên và chọn kinh nghiệm trước khi bắt đầu."; return; }
      state.name = name; state.experience = exp; save();
      const aDone = order.A.every((c) => state.answers[c]);
      startPart(aDone && !order.B.every((c) => state.answers[c]) && state.done.A ? "B" : "A");
    };
    document.querySelectorAll(".choice").forEach((b) => b.onclick = () => {
      current.label = b.dataset.label;
      if (current.label !== "NG") { current.x = ""; current.y = ""; }
      paintForm();
    });
    document.querySelectorAll(".cert").forEach((b) => b.onclick = () => { current.certainty = Number(b.dataset.cert); paintForm(); });
    $("photo").addEventListener("click", (ev) => {
      const r = ev.target.getBoundingClientRect();
      current.x = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)).toFixed(4);
      current.y = Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height)).toFixed(4);
      if (!offline && !current.label) current.label = "NG";
      current.types = [...document.querySelectorAll("#typeBox input:checked")].map((c) => c.value);
      paintForm();
    });
    document.querySelectorAll("#typeBox input").forEach((c) => c.onchange = () => {
      current.types = [...document.querySelectorAll("#typeBox input:checked")].map((x) => x.value);
    });
    $("clearMark").onclick = () => { current.x = ""; current.y = ""; paintForm(); };
    $("zoomBtn").onclick = () => {
      const z = $("viewer").classList.toggle("zoom");
      $("zoomBtn").textContent = z ? "Thu nhỏ" : "Phóng to";
    };
    $("saveBtn").onclick = () => {
      const err = commit();
      if (err) { $("formWarn").textContent = err; return; }
      if (offline) {
        const list = order[part];
        const next = list.findIndex((code, j) => j > idx && !state.answers[code]);
        if (next < 0) finish(); else { idx = next; render(); }
      } else if (idx < order[part].length - 1) { idx++; render(); } else { finish(); }
    };
    $("prevBtn").onclick = () => { if (idx > 0) { idx--; render(); } };
    $("jumpBtn").onclick = (e) => { e.preventDefault(); const k = order[part].findIndex((c) => !state.answers[c]); if (k >= 0) { idx = k; render(); } else finish(); };
    $("toIntro").onclick = (e) => { e.preventDefault(); intro(); };
    $("moreBtn").onclick = () => startPart("B");
    $("resendBtn").onclick = () => flush(true);
    $("csvBtn").onclick = download;
    $("copyBtn").onclick = async () => {
      try { await navigator.clipboard.writeText(rows()); $("sendStatus").textContent = "Đã sao chép. Hãy dán vào tin nhắn gửi người đã nhờ bạn."; }
      catch (e) { download(); }
    };
    $("reviewBtn").onclick = () => startPart(part, 0);
    $("resetBtn").onclick = (e) => {
      e.preventDefault();
      if (offline) return;
      if (!confirm("Xóa câu trả lời trên máy này để người khác đánh giá? Hãy chắc rằng câu trả lời đã được gửi hoặc đã tải về.")) return;
      state = newState(); save(); order = buildOrder(); intro(); status();
    };
    document.addEventListener("keydown", (ev) => {
      if ($("rate").hidden || ev.target.tagName === "INPUT") return;
      if (!offline && ev.key === "Enter") $("saveBtn").click();
    });
  }

  // ------------------------------------------------------------------ boot
  const source = offline
    ? Promise.resolve({items: window.OFFLINE_CODES.map(code => ({code,part:"A"})), examples:[]})
    : fetch("items.json", { cache: "no-store" }).then((r) => r.json());
  source.then((data) => {
    items = data.items; examples = data.examples;
    if (!state) { state = newState(); save(); }
    order = buildOrder();
    $("examples").innerHTML = examples.map((x) =>
      `<figure><img src="${x.file}" alt="Ví dụ: ${x.type}" loading="lazy"><figcaption>${x.type}</figcaption></figure>`).join("");
    wire(); status(); intro();
  }).catch(() => { document.body.insertAdjacentHTML("afterbegin", "<p class='warn'>Không tải được danh sách ảnh. Hãy tải lại trang.</p>"); });
})();
