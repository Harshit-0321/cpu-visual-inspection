// Inspect web front end. Talks only to the FastAPI service (same origin): /health, /inspect, /reviews, /inspections, /benchmarks.
const API = "";
const LOG_KEY = "inspect.history.v1";
const DEFAULT_MODEL = "padim";   // best overall on the benchmark; the others are under Advanced
const MODEL_ORDER = ["padim", "patch", "ensemble", "template", "pca", "edge", "colour"];
const MODELS = {
  padim:    { name: "PaDiM-style",        method: "Multi-layer MobileNetV3 features, one Gaussian per position" },
  patch:    { name: "Patch memory",       method: "MobileNetV3 patch features, nearest normal patch" },
  ensemble: { name: "Ensemble",           method: "Template + patch memory, max of normalised scores" },
  template: { name: "Template",           method: "Difference from median good image (OpenCV)" },
  pca:      { name: "PCA reconstruction", method: "Reconstruction error from 50 principal components" },
  edge:     { name: "Edge",               method: "Sobel edge strength vs. good parts (z-score)" },
  colour:   { name: "Colour",             method: "CIE Lab colour vs. good parts (z-score)" },
};
const VERDICT_TEXT = {
  Pass: "Within normal variation for this product.",
  Review: "Unusual appearance. Hold for a manual check.",
  Flag: "Strongly unusual. Quarantine and inspect.",
};
const OUTCOME = { good: "Good", confirmed_defect: "Defect", unsure: "Unsure" };

const $ = (id) => document.getElementById(id);
const S = { health: null, bench: null, model: DEFAULT_MODEL, file: null, thumb: null, origUrl: null, last: null, filter: "all", view: "overlay", busy: false };

// ---------------- helpers ----------------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (v, d = 4) => (v == null || isNaN(v) ? "-" : Number(v).toPrecision(d));
const ms = (v) => (v == null ? "-" : `${Math.round(v)} ms`);
const size = (b) => (b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} KB`);
const time = (iso, withDate = false) => {
  const d = new Date(iso); if (isNaN(d)) return "-";
  const t = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  return withDate ? `${d.toLocaleDateString([], { day: "2-digit", month: "short" })} ${t}` : t;
};
const modelName = (k) => MODELS[k]?.name || k;
const readLog = () => { try { return JSON.parse(localStorage.getItem(LOG_KEY)) || []; } catch { return []; } };
const writeLog = (rows) => { try { localStorage.setItem(LOG_KEY, JSON.stringify(rows.slice(0, 500))); } catch { /* storage full */ } };
function toast(msg) { const t = $("toast"); t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 2400); }

function thumbOf(file) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas"); c.width = 160; c.height = 86;
      const r = Math.max(c.width / img.width, c.height / img.height), w = img.width * r, h = img.height * r;
      c.getContext("2d").drawImage(img, (c.width - w) / 2, (c.height - h) / 2, w, h);
      resolve(c.toDataURL("image/jpeg", 0.8));
    };
    img.onerror = () => resolve(null);
    img.src = URL.createObjectURL(file);
  });
}

// ---------------- routing + clock ----------------
function route() {
  const r = (location.hash.replace("#/", "") || "inspect").split("?")[0];
  for (const p of ["inspect", "log", "models"]) $(`page-${p}`).hidden = p !== r;
  document.querySelectorAll(".tabs-top a").forEach((a) => a.classList.toggle("on", a.dataset.route === r));
  if (r === "log") renderLog();
  if (r === "models") renderModels();
}
window.addEventListener("hashchange", route);
setInterval(() => ($("clock").textContent = new Date().toLocaleTimeString([], { hour12: false })), 1000);

// ---------------- service status ----------------
async function loadHealth() {
  try {
    S.health = await (await fetch(`${API}/health`)).json();
    $("led-api").className = "led ok"; $("txt-api").textContent = "online";
    const db = S.health.database_available;
    $("led-db").className = `led ${db ? "ok" : "warn"}`; $("txt-db").textContent = db ? "connected" : "offline";
  } catch {
    $("led-api").className = "led bad"; $("txt-api").textContent = "offline";
    $("led-db").className = "led"; $("txt-db").textContent = "-";
    return;
  }
  const dets = S.health.detectors;
  if (!dets[S.model]) S.model = dets[DEFAULT_MODEL] ? DEFAULT_MODEL : Object.keys(dets)[0];
  const keys = [...MODEL_ORDER.filter((k) => dets[k]), ...Object.keys(dets).filter((k) => !MODEL_ORDER.includes(k))];
  const html = keys.map((k) => `<option value="${esc(k)}">${esc(modelName(k))}${k === DEFAULT_MODEL ? " (default)" : ""}</option>`).join("");
  const sel = $("model-select");
  if (sel.innerHTML !== html) sel.innerHTML = html;
  sel.value = S.model;
  renderFoot();
}
function renderFoot() {
  const d = S.health?.detectors[S.model];
  $("p-foot").innerHTML = d
    ? `Model <b>${esc(modelName(S.model))}</b> &middot; ${esc(d.version)}${S.model !== DEFAULT_MODEL ? " &middot; <b>advanced selection</b>" : ""}`
    : "Inspection service not reachable. Start it with: uvicorn api.main:app --port 8000";
}
$("model-select").addEventListener("change", (e) => { S.model = e.target.value; renderFoot(); toast(`Inspection model: ${modelName(S.model)}`); });

// ---------------- image loading ----------------
const viewer = $("viewer");
$("file").addEventListener("change", (e) => e.target.files[0] && setFile(e.target.files[0]));
["dragenter", "dragover"].forEach((t) => viewer.addEventListener(t, (e) => { e.preventDefault(); viewer.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) => viewer.addEventListener(t, (e) => { e.preventDefault(); viewer.classList.remove("drag"); }));
viewer.addEventListener("drop", (e) => e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]));

async function setFile(f) {
  S.file = f; S.last = null;
  if (S.origUrl) URL.revokeObjectURL(S.origUrl);
  S.origUrl = URL.createObjectURL(f);
  $("file-info").innerHTML = `<b>${esc(f.name)}</b> &middot; ${size(f.size)}`;
  $("run").disabled = false; $("run-compare").disabled = false;
  $("viewer-empty").hidden = true; $("frames").hidden = false; $("legend").hidden = true;
  $("img-orig").src = S.origUrl; $("img-heat").removeAttribute("src");
  setView("orig", false);
  clearPanel("Ready", "Press Inspect to evaluate this part.");
  $("compare-table").hidden = true;
  S.thumb = await thumbOf(f);
}

function setView(v, remember = true) {
  if (remember) S.view = v;
  viewer.classList.remove("view-overlay", "view-orig", "view-split");
  viewer.classList.add(`view-${v}`);
  document.querySelectorAll("#view-seg button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
}
document.querySelectorAll("#view-seg button").forEach((b) => b.addEventListener("click", () => {
  if (!S.last && b.dataset.view !== "orig") return toast("Run an inspection to see the anomaly overlay");
  setView(b.dataset.view);
}));
setView("overlay");

// ---------------- inspect ----------------
async function inspect(file, model) {
  const fd = new FormData(); fd.append("file", file, file.name); fd.append("detector", model);
  const r = await fetch(`${API}/inspect`, { method: "POST", body: fd });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `Inspection failed (HTTP ${r.status}).`);
  return body;
}

async function run() {
  if (!S.file || S.busy) return;
  S.busy = true; $("run").disabled = true; $("busy").hidden = false;
  $("run").querySelector(".spin").hidden = false; $("run").querySelector(".run-txt").textContent = "Inspecting";
  try {
    const r = await inspect(S.file, S.model);
    S.last = r;
    const log = readLog();
    log.unshift({ inspection_id: r.inspection_id, created_at: r.created_at, image_name: r.image_name, detector_name: r.detector_name,
                  detector_version: r.detector_version, score: r.score, recommendation: r.recommendation, reviewer_outcome: null,
                  latency_ms: r.latency_ms, quality_ok: r.photo_quality ? r.photo_quality.ok : null, thumb: S.thumb });
    writeLog(log);
    renderResult(); renderRecent();
  } catch (e) {
    clearPanel("Error", e.message);
  } finally {
    S.busy = false; $("run").disabled = !S.file; $("busy").hidden = true;
    $("run").querySelector(".spin").hidden = true; $("run").querySelector(".run-txt").textContent = "Inspect";
  }
}
$("run").addEventListener("click", run);
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !$("page-inspect").hidden && !["SELECT", "BUTTON", "INPUT"].includes(document.activeElement?.tagName)) run();
});

function clearPanel(word, sub) {
  $("verdict").className = "verdict v-none"; $("v-word").textContent = word; $("v-sub").textContent = sub;
  $("qwarn").hidden = true;
  for (const id of ["score-sec", "meas-sec", "disp-sec"]) $(id).hidden = true;
}

function renderResult() {
  const r = S.last, rec = r.recommendation;
  $("verdict").className = `verdict ${rec}`;
  $("v-word").textContent = rec.toUpperCase();
  $("v-sub").textContent = VERDICT_TEXT[rec] || "";
  const q = r.photo_quality;
  $("qwarn").hidden = !q || q.ok;
  if (q && !q.ok) $("qwarn").innerHTML = `<b>Retake recommended.</b> ${q.issues.map(esc).join(" ")} A Pass on this image is less reliable.`;

  // score meter
  const rc = r.review_cutoff, fc = r.flag_cutoff;
  const top = Math.max(r.display_range[1], r.score, fc ?? rc) * 1.05;
  const pct = (v) => Math.max(0, Math.min(100, (100 * v) / top));
  $("score-sec").hidden = false;
  $("score").textContent = num(r.score);
  const m = $("meter");
  m.querySelector(".m-pass").style.width = `${pct(rc)}%`;
  m.querySelector(".m-review").style.width = `${(fc != null ? pct(fc) : 100) - pct(rc)}%`;
  m.querySelector(".m-flag").style.display = fc != null ? "" : "none";
  $("needle").style.left = `${pct(r.score)}%`;
  $("meter-scale").innerHTML = `<span style="left:${pct(rc)}%">${num(rc)}</span>` + (fc != null ? `<span style="left:${pct(fc)}%">${num(fc)}</span>` : "");

  // measurements
  const t = r.timings_ms;
  $("meas-sec").hidden = false;
  $("meas").innerHTML = [
    ["Review limit", num(rc)],
    ["Flag limit", fc != null ? num(fc) : "-"],
    ["Image quality", q ? (q.ok ? "OK" : `<span class="warn">Retake</span>`) : "-"],
    ["Sharpness", q ? Math.round(q.sharpness) : "-"],
    ["Cycle time", ms(t.request_ms)],
    ["Model / prep", `${t.model_ms.toFixed(1)} / ${t.preprocess_ms.toFixed(1)} ms`],
    ["Inspection ID", esc(r.inspection_id.slice(0, 8))],
  ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");

  // images
  $("img-heat").src = r.heatmap_png_base64 ? `data:image/png;base64,${r.heatmap_png_base64}` : "";
  $("heat-cap").textContent = `Anomaly overlay (scale 0 to ${num(r.display_range[1], 3)})`;
  $("legend").hidden = false;
  setView(S.view === "orig" ? "overlay" : S.view);

  // disposition
  $("disp-sec").hidden = false;
  const saved = r.saved_to_history;
  document.querySelectorAll("#disp button").forEach((b) => { b.disabled = !saved; b.classList.remove("sel"); });
  const note = $("disp-note"); note.className = "note"; note.hidden = saved;
  if (!saved) note.textContent = "Database offline: dispositions cannot be recorded.";
  renderFoot();
}

document.querySelectorAll("#disp button").forEach((b) => b.addEventListener("click", async () => {
  const r = S.last; if (!r) return;
  const note = $("disp-note");
  try {
    const resp = await fetch(`${API}/reviews`, { method: "POST", headers: { "Content-Type": "application/json" },
                                                 body: JSON.stringify({ inspection_id: r.inspection_id, outcome: b.dataset.outcome }) });
    const body = await resp.json().catch(() => ({}));
    if (resp.status !== 201 || !body.saved) throw new Error(body.detail || `Not recorded (HTTP ${resp.status}).`);
    document.querySelectorAll("#disp button").forEach((x) => x.classList.toggle("sel", x === b));
    const log = readLog(), row = log.find((x) => x.inspection_id === r.inspection_id);
    if (row) { row.reviewer_outcome = b.dataset.outcome; writeLog(log); }
    note.className = "note ok"; note.hidden = false; note.textContent = `Recorded: ${OUTCOME[b.dataset.outcome]}`;
  } catch (e) { note.className = "note"; note.hidden = false; note.textContent = e.message; }
}));

// ---------------- advanced: compare models ----------------
$("adv-toggle").addEventListener("click", () => {
  const open = $("adv-toggle").getAttribute("aria-expanded") !== "true";
  $("adv-toggle").setAttribute("aria-expanded", open); $("adv-body").hidden = !open;
});
$("run-compare").addEventListener("click", async () => {
  if (!S.file || !S.health) return;
  const btn = $("run-compare"); btn.disabled = true; btn.textContent = "Running...";
  const keys = MODEL_ORDER.filter((k) => S.health.detectors[k]);
  const body = $("compare-body"); body.innerHTML = ""; $("compare-table").hidden = false;
  for (const k of keys) {
    const tr = document.createElement("tr"); if (k === S.model) tr.className = "current";
    tr.innerHTML = `<td>${esc(modelName(k))}${k === DEFAULT_MODEL ? ' <span class="tag default">Default</span>' : ""}</td><td class="r muted" colspan="5">running</td>`;
    body.appendChild(tr);
    try {
      const r = await inspect(S.file, k);
      tr.innerHTML = `<td>${esc(modelName(k))}${k === DEFAULT_MODEL ? ' <span class="tag default">Default</span>' : ""}</td>
        <td class="r">${num(r.score)}</td><td class="r">${num(r.review_cutoff)}</td><td class="r">${r.flag_cutoff != null ? num(r.flag_cutoff) : "-"}</td>
        <td><span class="res ${esc(r.recommendation)}">${esc(r.recommendation)}</span></td><td class="r">${ms(r.timings_ms.request_ms)}</td>`;
    } catch (e) {
      tr.innerHTML = `<td>${esc(modelName(k))}</td><td colspan="5" class="muted">${esc(e.message)}</td>`;
    }
  }
  btn.disabled = false; btn.textContent = "Run all models on this image";
});

// ---------------- recent strip ----------------
function renderRecent() {
  const rows = readLog().slice(0, 12);
  $("recent-strip").innerHTML = rows.length
    ? rows.map((x) => `<div class="rp ${esc(x.recommendation)}" title="${esc(x.image_name)} | ${esc(modelName(x.detector_name))} | score ${num(x.score)}">
        ${x.thumb ? `<img src="${x.thumb}" alt="">` : "<img alt=''>"}
        <div><b>${esc(x.recommendation)}</b><span>${time(x.created_at).slice(0, 5)}</span></div></div>`).join("")
    : `<div class="recent-none">Inspected parts will appear here.</div>`;
}

// ---------------- results log ----------------
async function logRows() {
  const local = readLog();
  if (S.health?.database_available) {
    try {
      const r = await fetch(`${API}/inspections?limit=200`);
      if (r.ok) {
        const thumbs = Object.fromEntries(local.map((x) => [x.inspection_id, x.thumb]));
        return { rows: (await r.json()).inspections.map((x) => ({ ...x, thumb: thumbs[x.inspection_id] })), db: true };
      }
    } catch { /* fall back */ }
  }
  return { rows: local, db: false };
}
async function renderLog() {
  const { rows, db } = await logRows();
  $("log-src").textContent = db ? "Source: records database (all stations)." : "Source: this browser. Connect the records database to keep a shared log across stations.";
  $("clear-log").hidden = db || !rows.length;
  const n = rows.length, c = (k) => rows.filter((x) => x.recommendation === k).length;
  const lat = rows.map((x) => x.latency_ms).filter((x) => x != null).sort((a, b) => a - b);
  const pct = (k) => (n ? ` <small>${Math.round((100 * c(k)) / n)}%</small>` : "");
  $("summary").innerHTML = [
    ["Inspected", n], ["Pass", c("Pass") + pct("Pass")], ["Review", c("Review") + pct("Review")], ["Flag", c("Flag") + pct("Flag")],
    ["Median cycle", lat.length ? `${Math.round(lat[Math.floor(lat.length / 2)])} ms` : "-"],
  ].map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");
  const shown = S.filter === "all" ? rows : rows.filter((x) => x.recommendation === S.filter);
  $("log-empty").hidden = shown.length > 0;
  $("log-body").innerHTML = shown.map((x) => `<tr>
      <td>${x.thumb ? `<img src="${x.thumb}" alt="">` : "<img alt=''>"}</td>
      <td class="mono">${time(x.created_at, true)}</td>
      <td>${esc(x.image_name)}</td>
      <td>${esc(modelName(x.detector_name))}</td>
      <td class="r">${num(x.score)}</td>
      <td><span class="res ${esc(x.recommendation)}">${esc(x.recommendation)}</span></td>
      <td>${x.reviewer_outcome ? esc(OUTCOME[x.reviewer_outcome] || x.reviewer_outcome) : '<span class="muted">-</span>'}</td>
      <td class="r">${ms(x.latency_ms)}</td></tr>`).join("");
}
document.querySelectorAll("#filter button").forEach((b) => b.addEventListener("click", () => {
  S.filter = b.dataset.f;
  document.querySelectorAll("#filter button").forEach((x) => x.classList.toggle("on", x === b));
  renderLog();
}));
$("clear-log").addEventListener("click", () => { writeLog([]); renderLog(); renderRecent(); toast("Local log cleared"); });
$("export").addEventListener("click", async () => {
  const { rows } = await logRows();
  const cols = ["created_at", "image_name", "detector_name", "detector_version", "score", "recommendation", "reviewer_outcome", "latency_ms"];
  const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(","))].join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = `inspection-log-${new Date().toISOString().slice(0, 10)}.csv`; a.click();
});

// ---------------- models ----------------
async function renderModels() {
  const dets = S.health?.detectors || {};
  if (!S.bench) { try { S.bench = await (await fetch(`${API}/benchmarks`)).json(); } catch { S.bench = { methods: {} }; } }
  const B = S.bench.methods || {};
  const keys = [...MODEL_ORDER.filter((k) => dets[k]), ...Object.keys(dets).filter((k) => !MODEL_ORDER.includes(k))];
  const valid = keys.filter((k) => B[k] && B[k].version === dets[k].version);
  const best = (f, hi = true) => { const v = valid.map((k) => f(B[k])); return hi ? Math.max(...v) : Math.min(...v); };
  const bAuc = best((b) => b.image_auroc), bRec = best((b) => b.defect_recall[0]), bGood = best((b) => b.good_alarms[0], false),
        bAp = best((b) => b.pixel_ap), bMs = best((b) => b.detector_ms_median, false);
  const cell = (v, isBest, txt) => `<td class="r${isBest ? " best" : ""}">${txt ?? v}</td>`;
  $("models-body").innerHTML = keys.map((k) => {
    const b = valid.includes(k) ? B[k] : null;
    const name = `<td>${esc(modelName(k))}${k === DEFAULT_MODEL ? ' <span class="tag default">Default</span>' : ""}</td>`;
    const method = `<td class="muted">${esc(MODELS[k]?.method || dets[k].name)}</td>`;
    if (!b) return `<tr>${name}${method}<td class="r muted" colspan="5">not evaluated</td><td class="mono">${esc(dets[k].version)}</td><td></td></tr>`;
    const [r, n] = b.defect_recall, [g, gn] = b.good_alarms;
    return `<tr class="${k === S.model ? "current" : ""}">${name}${method}
      ${cell(b.image_auroc, b.image_auroc === bAuc, b.image_auroc.toFixed(3))}
      ${cell(r, r === bRec, `${r}/${n}`)}
      ${cell(g, g === bGood, `${g}/${gn}`)}
      ${cell(b.pixel_ap, b.pixel_ap === bAp, b.pixel_ap.toFixed(3))}
      ${cell(b.detector_ms_median, b.detector_ms_median === bMs, `${b.detector_ms_median.toFixed(0)} ms`)}
      <td class="mono muted">${esc(dets[k].version)}</td>
      <td>${k === S.model ? '<span class="tag">In use</span>' : ""}</td></tr>`;
  }).join("");
}

// ---------------- start ----------------
renderRecent();
loadHealth().then(route);
setInterval(loadHealth, 30000);
