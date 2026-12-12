/* RetinaScan frontend: research and education only, not a medical device. */
"use strict";

const state = { model: null, info: null, models: [], samples: [], last: null, camClass: null, level: "image", gallery: null };
const CLASS_COLOR = { CNV: "var(--s1)", DME: "var(--s2)", DRUSEN: "var(--s3)", NORMAL: "var(--s4)" };
const URGENCY = {
  urgent: { icon: "⚠", label: "Urgent referral", note: "See an eye specialist promptly." },
  routine: { icon: "◷", label: "Routine referral", note: "Arrange a routine eye specialist appointment." },
  none: { icon: "✓", label: "No referral suggested", note: "Keep having regular eye examinations." },
};

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x == null ? "–" : `${(100 * x).toFixed(d)}%`);
const fmt = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

/* ---------- disclaimer ---------- */
function initDisclaimer() {
  const key = "retinascan_disclaimer_v1";
  const modal = $("#disclaimer");
  if (localStorage.getItem(key) !== "accepted") {
    modal.hidden = false;
    $("#accept").focus();
  }
  $("#accept").addEventListener("click", () => {
    localStorage.setItem(key, "accepted");
    modal.hidden = true;
  });
}

/* ---------- tabs ---------- */
function initTabs() {
  document.querySelectorAll(".tabs button").forEach((b) =>
    b.addEventListener("click", () => showTab(b.dataset.tab)));
}
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== `tab-${name}`));
}

/* ---------- models ---------- */
async function loadModels() {
  const res = await api("/api/models");
  state.models = res.models;
  if (!res.models.length) throw new Error("No exported model found in models/. Run the evaluation notebook's export step.");
  state.model = res.default;
  const sel = $("#model-select");
  sel.innerHTML = res.models.map((m) => `<option value="${esc(m.key)}">${esc(m.model_name)}</option>`).join("");
  $("#model-pick").hidden = res.models.length < 2;
  sel.addEventListener("change", async () => { state.model = sel.value; await loadModel(); });
  await loadModel();
}

async function loadModel() {
  state.info = await api(`/api/info?model=${encodeURIComponent(state.model)}`);
  state.gallery = null;
  $("#gallery").innerHTML = "";
  $("#gallery-summary").innerHTML = "";
  $("#gallery-filters").hidden = true;
  await loadSamples();
  renderReport();
  renderAbout();
}

/* ---------- analyse ---------- */
function initUpload() {
  const drop = $("#drop"), input = $("#file");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { if (input.files[0]) analyse(input.files[0], input.files[0].name); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) analyse(f, f.name); });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) { showTab("analyse"); analyse(item.getAsFile(), "pasted image"); }
  });
  $("#show-labels").addEventListener("change", renderSampleStrip);
}

async function loadSamples() {
  const res = await api(`/api/samples?model=${encodeURIComponent(state.model)}`);
  state.samples = res.samples;
  renderSampleStrip();
}

function renderSampleStrip() {
  const show = $("#show-labels").checked;
  $("#sample-strip").innerHTML = state.samples.map((s, i) => `
    <button class="sample" data-i="${i}" title="${show ? esc(s.label) : "test scan " + (i + 1)}" aria-label="Analyse test scan ${i + 1}${show ? ", label " + esc(s.label) : ""}">
      <img src="${esc(s.url)}" alt="" loading="lazy">${show ? `<span class="tag">${esc(s.label)}</span>` : ""}
    </button>`).join("");
  document.querySelectorAll(".sample").forEach((b) => b.addEventListener("click", () => analyseSample(state.samples[+b.dataset.i])));
}

async function analyseSample(s) {
  const blob = await (await fetch(s.url)).blob();
  analyse(blob, s.file, s.label);
}

async function analyse(fileOrBlob, name, trueLabel = null) {
  showTab("analyse");
  const box = $("#result");
  box.classList.remove("empty");
  box.innerHTML = `<p><span class="spinner"></span>Analysing ${esc(name)}…</p>`;
  $("#education").hidden = true;
  const fd = new FormData();
  fd.append("file", fileOrBlob, name);
  fd.append("model", state.model);
  try {
    const res = await api("/api/predict", { method: "POST", body: fd });
    state.last = { ...res, name, trueLabel };
    state.camClass = res.predicted_class;
    renderResult();
  } catch (err) {
    box.innerHTML = `<div class="alert bad"><strong>Could not analyse this file.</strong> ${esc(err.message)}</div>`;
  }
}

function renderResult() {
  const r = state.last, info = state.info;
  const ci = info.condition_info.classes;
  const u = URGENCY[r.urgency];
  const cls = r.predicted_class;
  const notOct = !r.looks_like_oct;
  const trueLine = r.trueLabel
    ? `<p class="small muted">True label (dataset): <strong>${esc(r.trueLabel)}</strong> · ${r.trueLabel === cls ? "✓ correct" : "✗ wrong"}</p>` : "";

  const warnings = [];
  if (notOct) warnings.push(`<div class="alert bad"><strong>This doesn't look like a retinal OCT scan</strong> (${r.not_oct_reasons.map(esc).join("; ")}). The result below is probably meaningless. This is a basic check, not a guarantee.</div>`);
  if (r.uncertain) warnings.push(`<div class="alert warn"><strong>Uncertain: needs specialist review.</strong> The model's top answer has ${pct(r.confidence)} probability${r.margin < info.uncertain_rule.margin_below ? `, only ${pct(r.margin)} ahead of the next class` : ""}.</div>`);
  if (r.urgent_by_threshold_only) warnings.push(`<div class="alert info">The most likely class is ${esc(cls)}, but the combined probability of the urgent classes (CNV + DME) is ${pct(r.p_urgent)}, above the safety threshold of ${pct(r.urgent_threshold)}, so the scan is flagged for urgent referral.</div>`);

  const bars = info.classes.map((c) => `
    <button class="bar-row" data-c="${esc(c)}" aria-pressed="${c === state.camClass}" title="Show the heatmap for ${esc(c)}">
      <span><span class="swatch" style="background:${CLASS_COLOR[c]}"></span>${esc(ci[c].display_name)}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${(100 * r.probabilities[c]).toFixed(1)}%;background:${CLASS_COLOR[c]}"></span></span>
      <span class="bar-val">${pct(r.probabilities[c])}</span>
    </button>`).join("");

  $("#result").innerHTML = `
    ${warnings.join("")}
    <div class="${notOct ? "dim" : ""}">
      <div class="res-head">
        <div>
          <div class="res-class">${esc(ci[cls].display_name)} · ${pct(r.confidence)}</div>
          <div class="res-full">${esc(ci[cls].full_name)}</div>
        </div>
        <span class="badge ${r.urgency}" role="status"><span aria-hidden="true">${u.icon}</span>${u.label}</span>
      </div>
      ${trueLine}
      <div class="bars" role="group" aria-label="Class probabilities (click to change the heatmap)">${bars}</div>
      <div class="cam-box"><div class="cam">
        <img src="${r.scan_png}" alt="The uploaded scan">
        <img class="heat" id="heat" src="${r.heatmaps[state.camClass]}" alt="Grad-CAM heatmap for ${esc(state.camClass)}" style="opacity:0.7">
      </div></div>
      <div class="cam-ctl">
        <span>Heatmap for <strong id="cam-name">${esc(state.camClass)}</strong> (click a bar to change). Red = regions that most increased this class's score.</span>
        <label>Heatmap opacity <input type="range" id="opacity" min="0" max="1" step="0.05" value="0.7"></label>
      </div>
      <p class="meta-line">${esc(r.name)} · ${r.image_size[0]}×${r.image_size[1]} px · model ${esc(info.model_name)} · ${fmt(r.latency_ms.total, 0)} ms (model ${fmt(r.latency_ms.model, 0)} ms)</p>
    </div>`;

  document.querySelectorAll(".bar-row").forEach((b) => b.addEventListener("click", () => {
    state.camClass = b.dataset.c;
    $("#heat").src = r.heatmaps[state.camClass];
    $("#heat").alt = `Grad-CAM heatmap for ${state.camClass}`;
    $("#cam-name").textContent = state.camClass;
    document.querySelectorAll(".bar-row").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.c === state.camClass)));
  }));
  $("#opacity").addEventListener("input", (e) => ($("#heat").style.opacity = e.target.value));
  renderEducation(cls, r.urgency);
}

function renderEducation(cls, urgency) {
  const all = state.info.condition_info;
  const c = all.classes[cls];
  const reviewed = all.reviewed_by && all.reviewed_on;
  $("#education").hidden = false;
  $("#education").innerHTML = `
    <h3>About ${esc(c.full_name)}</h3>
    ${reviewed ? "" : `<p class="alert warn small">Draft text: not yet checked by a person against its sources.</p>`}
    <dl>
      <dt>What it is</dt><dd>${esc(c.what_it_is)}</dd>
      <dt>What it looks like on OCT</dt><dd>${esc(c.what_it_looks_like_on_oct)}</dd>
      <dt>Why it matters</dt><dd>${esc(c.why_it_matters)}</dd>
      <dt>What to do</dt><dd>${esc(c.advice)}${urgency === "urgent" && c.urgency !== "urgent" ? " Because this scan was flagged as possibly urgent, see an eye specialist promptly." : ""}</dd>
      <dt>Sources</dt><dd>${(c.sources || []).map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.name)}</a>`).join("<br>")}</dd>
    </dl>
    <p class="small muted">Educational information only, not medical advice. This tool cannot diagnose anything.</p>`;
}

/* ---------- gallery ---------- */
function initGallery() {
  $("#run-gallery").addEventListener("click", runGallery);
  $("#f-class").innerHTML = `<option value="">all</option>` + ["CNV", "DME", "DRUSEN", "NORMAL"].map((c) => `<option>${c}</option>`).join("");
  $("#f-class").addEventListener("change", renderGallery);
  $("#f-result").addEventListener("change", renderGallery);
}

async function runGallery() {
  const btn = $("#run-gallery");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>Running…`;
  try {
    const fd = new FormData();
    fd.append("model", state.model);
    state.gallery = await api("/api/predict_samples", { method: "POST", body: fd });
    $("#gallery-filters").hidden = false;
    renderGallery();
  } catch (err) {
    $("#gallery-summary").innerHTML = `<div class="alert bad">${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Run again";
  }
}

function renderGallery() {
  const g = state.gallery;
  if (!g) return;
  const res = g.results;
  const urgentOk = res.filter((r) => r.urgency_correct).length;
  const unc = res.filter((r) => r.uncertain).length;
  const flagged = res.filter((r) => !r.looks_like_oct).length;
  $("#gallery-summary").innerHTML = `
    <div class="pill">Correct class <b>${g.n_correct} / ${g.n}</b> (${pct(g.accuracy)})</div>
    <div class="pill">Urgent / not urgent correct <b>${urgentOk} / ${g.n}</b></div>
    <div class="pill">Uncertain <b>${unc}</b></div>
    <div class="pill">Flagged "not OCT" <b>${flagged}</b></div>
    <div class="pill">Batch time <b>${fmt(g.batch_ms, 0)} ms</b></div>`;
  const fc = $("#f-class").value, fr = $("#f-result").value;
  const shown = res.filter((r) => (!fc || r.label === fc) &&
    (!fr || (fr === "correct" && r.correct) || (fr === "wrong" && !r.correct) || (fr === "uncertain" && r.uncertain)));
  $("#gallery").innerHTML = shown.map((r) => `
    <button class="g-item ${r.correct ? "ok" : "bad"}" data-file="${esc(r.file)}">
      <img src="${esc(r.url)}" alt="Test scan, true label ${esc(r.label)}" loading="lazy">
      <div class="g-body">
        <div><span class="mark ${r.correct ? "ok" : "bad"}">${r.correct ? "✓" : "✗"}</span> predicted <strong>${esc(r.predicted_class)}</strong> ${pct(r.confidence, 0)}</div>
        <div class="muted">true ${esc(r.label)} → ${URGENCY[r.urgency].label.toLowerCase()}</div>
        ${r.uncertain ? `<span class="tagline">uncertain</span>` : ""}${!r.looks_like_oct ? ` <span class="tagline">flagged not OCT</span>` : ""}
      </div>
    </button>`).join("") || `<p class="muted">No scans match the filter.</p>`;
  document.querySelectorAll(".g-item").forEach((b) => b.addEventListener("click", () => {
    const s = state.samples.find((x) => x.file === b.dataset.file);
    if (s) analyseSample(s);
  }));
}

/* ---------- report ---------- */
function initReport() {
  document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
    state.level = b.dataset.level;
    document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderReport();
  }));
}

function levelMetrics() {
  const m = state.info.metrics;
  if (state.level === "case") return m.case_level;
  return {
    acc: m.test_acc, balanced_acc: m.balanced_acc, macro_f1: m.macro_f1, per_class: m.per_class, urgent: m.urgent,
    ci95: m.ci95, ece: m.ece, confusion: state.info.confusion, roc_points: state.info.roc_points,
    n_images: m.n_test_images, n_patients: m.n_test_patients,
  };
}

function renderReport() {
  const info = state.info, m = levelMetrics(), ci = m.ci95 || {};
  const cl = info.metrics.case_level;
  $("#report-title").textContent = `Model report: ${info.model_name}`;
  $("#report-sub").textContent = `Test set used once: ${info.metrics.n_test_images} scans from ${info.metrics.n_test_patients} patients (${cl.n_cases} cases). 95% CIs from 1,000 resamples of patients.`;
  $("#level-note").textContent = state.level === "case"
    ? "Per case: all scans of one patient with the same label form one case (≈ one eye at one visit), and each case counts once. Closer to how referral works: a patient is referred, not a scan."
    : "Per scan: every test scan counts once, so patients with many scans weigh more.";
  const tile = (label, v, key, isPct = true) => `
    <div class="tile"><div class="lbl">${label}</div><div class="val">${isPct ? pct(v) : fmt(v)}</div>
    <div class="ci">${ci[key] ? `95% CI ${isPct ? pct(ci[key][0]) : fmt(ci[key][0])} – ${isPct ? pct(ci[key][1]) : fmt(ci[key][1])}` : "&nbsp;"}</div></div>`;
  $("#stat-tiles").innerHTML = [
    tile("Accuracy", m.acc, "acc"),
    tile("Balanced accuracy", m.balanced_acc, "bal_acc"),
    tile("Macro F1", m.macro_f1, "macro_f1"),
    tile("Urgent referral sensitivity", m.urgent.sensitivity, "urgent_sensitivity"),
    tile("Urgent referral specificity", m.urgent.specificity, "urgent_specificity"),
    tile("Urgent ROC-AUC", m.urgent.auc, "urgent_auc", false),
  ].join("") + `<div class="tile"><div class="lbl">Missed urgent ${state.level === "case" ? "cases" : "scans"}</div><div class="val">${m.urgent.missed_urgent}</div><div class="ci">of ${m.urgent.n_urgent} urgent · threshold ${fmt(m.urgent.threshold)}</div></div>`;

  // Targets in both views, and say when the 95% CI reaches below the target:
  // a point estimate just above a target is not evidence that the target is met.
  const t = [["accuracy", m.acc, 0.95, "acc"], ["balanced accuracy", m.balanced_acc, 0.93, "bal_acc"],
             ["urgent sensitivity", m.urgent.sensitivity, 0.97, "urgent_sensitivity"]];
  $("#targets").innerHTML = `Plan targets (${state.level === "case" ? "per case" : "per scan"}): ` + t.map(([n, v, x, k]) => {
    const lo = ci[k] ? ci[k][0] : null;
    const note = v >= x && lo !== null && lo < x ? ` · CI lower end ${pct(lo)} is below the target` : "";
    return `<span class="target ${v >= x ? "met" : "not"}">${v >= x ? "✓ met" : "✗ not met"}: ${n} ${pct(v)} (target ≥ ${pct(x, 0)})${note}</span>`;
  }).join("");
  renderConfusion(m.confusion);
  renderRoc(m);
  renderPerClass(m);
  const f = info.figures;
  $("#fig-calibration").src = f.calibration || "";
  $("#fig-curves").src = f.curves || "";
  $("#fig-gradcam").src = f.gradcam_grid || "";
  $("#fig-mistakes").src = f.confident_mistakes || "";
  $("#fig-mistakes").closest(".card").hidden = !f.confident_mistakes;
  renderModelCard();
}

function renderConfusion(cm) {
  const classes = state.info.classes;
  const rows = cm.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    return `<tr><th scope="row">${esc(classes[i])}</th>${row.map((v, j) => {
      const share = v / total;
      const bg = `rgba(37,125,224,${(0.06 + 0.94 * share).toFixed(3)})`;
      const ink = share > 0.55 ? "#fff" : "var(--ink)";
      return `<td class="cell" style="background:${bg};color:${ink}" title="true ${esc(classes[i])}, predicted ${esc(classes[j])}: ${v} (${pct(share)})">${v}<small>${pct(share)}</small></td>`;
    }).join("")}</tr>`;
  }).join("");
  $("#confusion").innerHTML = `<table class="data cm"><thead><tr><th>true ↓ / predicted →</th>${classes.map((c) => `<th style="text-align:center">${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`;
}

function rocSvg(series, opts = {}) {
  const W = 300, H = 260, L = 40, R = 10, T = 10, B = 34;
  const x = (v) => L + v * (W - L - R), y = (v) => T + (1 - v) * (H - T - B);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  let g = ticks.map((t) => `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${y(0)}" y2="${y(1)}"/><line class="grid" x1="${x(0)}" x2="${x(1)}" y1="${y(t)}" y2="${y(t)}"/>
    <text x="${x(t)}" y="${H - B + 14}" text-anchor="middle">${t}</text><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`).join("");
  g += `<line class="axis" x1="${x(0)}" x2="${x(1)}" y1="${y(0)}" y2="${y(0)}"/><line class="axis" x1="${x(0)}" x2="${x(0)}" y1="${y(0)}" y2="${y(1)}"/>`;
  g += `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="var(--axis)" stroke-dasharray="3 3"/>`;
  g += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">1 − specificity</text>`;
  g += `<text transform="translate(11 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">sensitivity</text>`;
  for (const s of series) {
    const d = s.fpr.map((f, i) => `${i ? "L" : "M"}${x(f).toFixed(1)},${y(s.tpr[i]).toFixed(1)}`).join("");
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
  }
  if (opts.point) g += `<circle cx="${x(opts.point[0])}" cy="${y(opts.point[1])}" r="5" fill="var(--ink)" stroke="var(--surface)" stroke-width="2"/>`;
  g += `<circle class="hover-dot" r="4.5" fill="var(--surface)" stroke-width="2" visibility="hidden"/>`;
  g += `<rect class="hit" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/>`;
  return { svg: `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(opts.label || "ROC curve")}">${g}</svg>`, x, y, L, R, T, B, W, H };
}

function attachRocHover(container, series, geo) {
  const svg = container.querySelector("svg"), dot = svg.querySelector(".hover-dot"), tip = $("#tooltip");
  svg.querySelector(".hit").addEventListener("mousemove", (e) => {
    const box = svg.getBoundingClientRect();
    const sx = (e.clientX - box.left) * (geo.W / box.width), sy = (e.clientY - box.top) * (geo.H / box.height);
    let best = null;
    for (const s of series) s.fpr.forEach((f, i) => {
      const d = (geo.x(f) - sx) ** 2 + (geo.y(s.tpr[i]) - sy) ** 2;
      if (!best || d < best.d) best = { d, s, f, t: s.tpr[i] };
    });
    if (!best) return;
    dot.setAttribute("cx", geo.x(best.f)); dot.setAttribute("cy", geo.y(best.t));
    dot.setAttribute("stroke", best.s.color); dot.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.innerHTML = `${esc(best.s.name)} · sensitivity ${pct(best.t)} · specificity ${pct(1 - best.f)}`;
    tip.style.left = `${e.clientX + 12}px`; tip.style.top = `${e.clientY + 12}px`;
  });
  svg.querySelector(".hit").addEventListener("mouseleave", () => { tip.hidden = true; dot.setAttribute("visibility", "hidden"); });
}

function renderRoc(m) {
  const classes = state.info.classes;
  const cls = classes.filter((c) => m.roc_points[c]).map((c) => ({ name: c, color: CLASS_COLOR[c], ...m.roc_points[c] }));
  const urg = [{ name: "urgent (CNV or DME)", color: "var(--critical)", ...m.roc_points.URGENT }];
  const a = rocSvg(cls, { label: "One-vs-rest ROC curves per class" });
  const b = rocSvg(urg, { label: "ROC curve for urgent referral", point: [1 - m.urgent.specificity, m.urgent.sensitivity] });
  $("#roc").innerHTML = `<div class="roc-wrap">
    <div><div class="chart-title">Per class (one vs rest)</div><div id="roc-a">${a.svg}</div>
      <div class="legend">${cls.map((s) => `<span><span class="swatch" style="background:${s.color}"></span>${esc(s.name)} AUC ${fmt(m.per_class[s.name].auc)}</span>`).join("")}</div></div>
    <div><div class="chart-title">Urgent referral (CNV or DME)</div><div id="roc-b">${b.svg}</div>
      <div class="legend"><span><span class="swatch" style="background:var(--critical)"></span>AUC ${fmt(m.urgent.auc)}</span><span>● operating point (threshold ${fmt(m.urgent.threshold)})</span></div></div>
  </div>`;
  attachRocHover($("#roc-a"), cls, a);
  attachRocHover($("#roc-b"), urg, b);
}

function renderPerClass(m) {
  const ci = m.ci95 || {};
  const rows = Object.entries(m.per_class).map(([c, v]) => `<tr><td><span class="swatch" style="background:${CLASS_COLOR[c]}"></span>${esc(c)}</td>
    <td>${pct(v.sensitivity)}</td><td>${ci["sensitivity_" + c] ? `${pct(ci["sensitivity_" + c][0])} – ${pct(ci["sensitivity_" + c][1])}` : "–"}</td>
    <td>${pct(v.specificity)}</td><td>${pct(v.precision)}</td><td>${fmt(v.f1)}</td><td>${fmt(v.auc)}</td><td>${v.support}</td></tr>`).join("");
  $("#per-class").innerHTML = `<table class="data"><thead><tr><th>class</th><th>sensitivity</th><th>95% CI</th><th>specificity</th><th>precision</th><th>F1</th><th>ROC-AUC</th><th>${state.level === "case" ? "cases" : "scans"}</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderModelCard() {
  const i = state.info;
  const rows = [
    ["Architecture", `${i.arch} (${i.pretrained ? "ImageNet-pretrained" : "trained from scratch, no pretrained weights"})`],
    ["Parameters", `${(i.num_params / 1e6).toFixed(2)} M`],
    ["Input", `${i.in_channels}-channel grayscale, scan resized to 192×192, evaluated at ${i.eval_size} px${i.tta ? " with flip averaging" : ""}`],
    ["Training", `${i.epochs} epochs, ${fmt(i.train_time_min, 0)} min on a laptop RTX 5050`],
    ["Weights used", i.weights === "ema" ? "exponential moving average (EMA)" : "raw"],
    ["Calibration", `temperature ${fmt(i.temperature)} (fitted on validation)`],
    ["Urgent threshold", `P(CNV) + P(DME) ≥ ${fmt(i.urgent_threshold)} (chosen on validation for ≥ 97% sensitivity)`],
    ["CPU time per scan", `${fmt(i.inference_ms_cpu, 0)} ms`],
    ["Model file size", `${fmt(i.model_size_mb, 1)} MB`],
    ["Exported", i.exported_at],
  ];
  $("#model-card").innerHTML = `<table class="data">${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td style="text-align:left">${esc(v)}</td></tr>`).join("")}</table>`;
}

/* ---------- about ---------- */
function renderAbout() {
  const d = state.info.data_report;
  const dup = d?.duplicates, ov = d?.original_split_overlap;
  const split = d?.per_split || [];
  const sp = (name) => split.find((s) => s.split === name);
  const dataBits = d ? `
    <ul>
      <li>${dup.n_images_in.toLocaleString()} OCT scans in the Kermany dataset. After cleaning: ${dup.n_images_out.toLocaleString()} scans of ${dup.n_patients_out.toLocaleString()} patients.</li>
      <li>${dup.n_images_dropped_extra_copies.toLocaleString()} duplicate copies removed; ${dup.n_images_dropped_label_conflict} scans removed because the same image carried two different labels.</li>
      <li>Split 80 / 10 / 10 <strong>by patient</strong>: train ${sp("train")?.images.toLocaleString()} scans (${sp("train")?.patients} patients), validation ${sp("val")?.images.toLocaleString()} (${sp("val")?.patients}), test ${sp("test")?.images.toLocaleString()} (${sp("test")?.patients}). No patient appears in two splits.</li>
      <li>Why this matters: ${ov.orig_test_patients_also_in_orig_train} of the ${ov.orig_test_patients} patients in the dataset's original test folder also appear in its training folder, which inflates results reported on that split.</li>
    </ul>` : "<p>Data report not found.</p>";
  $("#about").innerHTML = `
    <h2>The problem</h2>
    <p>Optical coherence tomography (OCT) shows the layers of the retina in cross-section. Two leading causes of vision loss are visible on it: <strong>age-related macular degeneration</strong> (early stage: drusen; advanced "wet" stage: choroidal neovascularisation, CNV) and <strong>diabetic macular edema</strong> (DME). CNV and DME need prompt specialist care, but reading scans takes trained specialists, who are scarce in many regions.</p>
    <p>RetinaScan shows how a CNN can <strong>triage</strong> a scan in seconds: class probabilities, an urgency level, and a heatmap of the regions that drove the prediction.</p>
    <h2>SDG 3: Good Health and Well-being</h2>
    <ul>
      <li><strong>3.4</strong> reduce premature mortality and illness from non-communicable diseases, including complications of diabetes;</li>
      <li><strong>3.8</strong> access to quality essential health services;</li>
      <li><strong>3.d</strong> early warning and risk reduction for health risks.</li>
    </ul>
    <h2>How the model works</h2>
    <p>A residual convolutional network (${(state.info.num_params / 1e6).toFixed(1)} M parameters) designed and <strong>trained from scratch</strong>, without pretrained weights, on grayscale B-scans resized to 192×192. Training used class-balanced sampling, realistic OCT augmentation (no vertical flips: retinal layers have a fixed orientation) and weight averaging. All choices (weights, input size, calibration, urgent threshold) were made on the validation set; the test set was used once. Grad-CAM heatmaps show where the network looked.</p>
    <h2>Data</h2>${dataBits}
    <h2>Limitations</h2>
    <ul>
      <li><strong>Not clinically validated</strong>, and not a medical device.</li>
      <li>One public dataset from a limited set of clinics and devices; performance on other devices and populations is unknown and likely lower.</li>
      <li>Only four categories; other eye diseases are not recognised and may be called "normal".</li>
      <li>Missing urgent cases is the costliest error. Per case, urgent sensitivity on the test set was ${pct(state.info.metrics.case_level.urgent.sensitivity)}: some urgent cases would not have been referred.</li>
      <li>The dataset contains label noise (some identical scans carry different labels), and results vary noticeably depending on which patients land in the test set.</li>
      <li>The "not an OCT scan" check is a simple heuristic, not a guarantee.</li>
    </ul>
    <h2>Future work</h2>
    <ul><li>Comparison with an ImageNet-pretrained model on the same split.</li><li>External validation on data from other clinics and devices.</li><li>An option to abstain and refer when the model is unsure.</li></ul>
    <h2>Dataset and citation</h2>
    <p>Kermany D., Zhang K., Goldbaum M. (2018). <em>Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.</em> Mendeley Data, v2. CC BY 4.0. <a href="https://doi.org/10.17632/rscbjbr9sj.2" target="_blank" rel="noopener noreferrer">doi:10.17632/rscbjbr9sj.2</a></p>
    <p>Kermany D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. <em>Cell</em> 172(5), 1122–1131.</p>`;
}

/* ---------- start ---------- */
(async function main() {
  initDisclaimer();
  initTabs();
  initUpload();
  initGallery();
  initReport();
  try {
    await loadModels();
  } catch (err) {
    $("#result").innerHTML = `<div class="alert bad"><strong>The app could not start.</strong> ${esc(err.message)}</div>`;
  }
})();
