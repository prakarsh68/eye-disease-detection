/* RetinaScan frontend: research and education only, not a medical device. */
"use strict";

const state = {
  model: null, info: null, models: [], samples: [], last: null, camClass: null,
  view: "overlay", opacity: 0.7, wipe: 50, level: "image", gallery: null,
  tp: null, exThr: {}, drill: null, page: null, heroFor: null, runId: 0,
};
const CLASS_COLOR = { CNV: "var(--s1)", DME: "var(--s2)", DRUSEN: "var(--s3)", NORMAL: "var(--s4)" };
const URGENCY = {
  urgent: { icon: "⚠", label: "Urgent referral", note: "See an eye specialist promptly." },
  routine: { icon: "◷", label: "Routine referral", note: "Arrange a routine eye specialist appointment." },
  none: { icon: "✓", label: "No referral suggested", note: "Keep having regular eye examinations." },
};
const PAGES = ["home", "analyse", "results"];
// old links keep working: [page, element to scroll to]
// "The project" page is hidden for now: its old links land on Home
const ROUTES = { project: ["home", "page-home"], how: ["home", "page-home"], about: ["home", "page-home"], gallery: ["analyse", "tab:gallery"] };
const TARGET_SENS = 0.97;

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x == null || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(d)}%`);
const fmt = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));
const int = (x) => (x == null ? "–" : Number(x).toLocaleString("en-US"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

/* ======================= shell ======================= */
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

function route() {
  const m = location.hash.match(/^#\/(\w+)/);
  const key = m ? m[1] : "home";
  if (ROUTES[key]) {
    const [page, anchor] = ROUTES[key];
    showPage(page, key === "project" ? "project" : page);
    if (anchor.startsWith("tab:")) setTab(page, anchor.slice(4));
    else requestAnimationFrame(() => scrollToId(anchor));
    return;
  }
  showPage(PAGES.includes(key) ? key : "home");
}
function scrollToId(id) {
  const el = document.getElementById(id);
  if (el) window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - 96, behavior: reduceMotion ? "auto" : "smooth" });
}
function go(page) {
  if (location.hash !== `#/${page}`) location.hash = `#/${page}`;
  else showPage(page);
}
function showPage(page, navKey = page) {
  const changed = state.page !== page;
  state.page = page;
  document.body.dataset.page = page;
  PAGES.forEach((p) => ($(`#page-${p}`).hidden = p !== page));
  $$(".nav a").forEach((a) => (a.dataset.page === navKey ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  moveNavInk();
  if (changed) window.scrollTo({ top: 0 });
  if (changed) observeReveals();
  if (page === "results" && state.info) { ensureTestPreds().then(renderExplorer).catch(explorerError); if (changed) playOutcome(); }
  if (page === "home" && state.info) startClinic();
}

function initSubtabs() {
  $$(".subtabs").forEach((bar) => $$("button", bar).forEach((b) => b.addEventListener("click", () => setTab(bar.dataset.group, b.dataset.tab))));
}
function setTab(group, tab) {
  $$(`.subtabs[data-group="${group}"] button`).forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $$(`.subpanel[data-group="${group}"]`).forEach((p) => (p.hidden = p.dataset.tab !== tab));
  if (group === "results" && tab === "overview") playOutcome();
  observeReveals();
}

/* ======================= models ======================= */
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
  Object.assign(state, { gallery: null, tp: null, exThr: {}, drill: null, heroFor: null });
  $("#gallery").innerHTML = "";
  $("#gallery-summary").innerHTML = "";
  $("#gallery-filters").hidden = true;
  drillReset();
  await loadSamples();
  renderHome();
  renderReport();
  route();
}

/* ======================= home ======================= */
function renderHome() {
  const i = state.info, m = i.metrics, d = i.data_report;
  const stats = [];
  if (d) stats.push([d.duplicates.n_images_out, "int", "OCT scans after cleaning", "scans"], [d.duplicates.n_patients_out, "int", "patients", "patients"]);
  stats.push([m.test_acc, "pct", "test accuracy (per scan)", "acc"], [m.urgent.auc, "auc", "urgent-referral ROC-AUC", "auc"]);
  if (i.inference_ms_cpu) stats.push([i.inference_ms_cpu, "ms", "per scan on a laptop CPU", "speed"]);
  $("#home-stats").innerHTML = stats.map(([v, f, l, ic], k) => `<div class="stat reveal" style="--d:${k * 0.07}s"><span class="stat-ic" aria-hidden="true">${STAT_ICON[ic]}</span><div><div class="v" data-count="${v}" data-fmt="${f}">${COUNT_FMT[f](v)}</div><div class="l">${l}</div></div></div>`).join("");

  // condition explorer: four tabs and one large panel (real scan, diagram, description)
  const ci = i.condition_info.classes;
  $("#home-conditions").innerHTML = `
    <div class="cx-tabs" role="tablist" aria-label="Conditions">${i.classes.map((c, k) => `
      <button role="tab" data-c="${esc(c)}" aria-selected="${k === 0}" style="--c:${CLASS_COLOR[c]}">
        <span class="cx-dot"></span><span class="cx-name">${esc(ci[c].display_name)}</span>
        <span class="cx-u ${i.urgency_of_class[c]}">${URGENCY[i.urgency_of_class[c]].label}</span>
      </button>`).join("")}
    </div>
    <div class="cx-panel" id="cx-panel" role="tabpanel"></div>`;
  $$("#home-conditions .cx-tabs button").forEach((b) => b.addEventListener("click", () => showCondition(b.dataset.c)));
  showCondition(i.classes[0]);
  observeReveals();
}

function showCondition(c) {
  const i = state.info, info = i.condition_info.classes[c], u = URGENCY[i.urgency_of_class[c]];
  const sample = (state.samples || []).find((s) => s.label === c);
  $$("#home-conditions .cx-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.c === c)));
  const panel = $("#cx-panel");
  panel.style.setProperty("--c", CLASS_COLOR[c]);
  panel.innerHTML = `
    <figure class="cx-scan">${sample ? `<img src="${esc(sample.url)}" alt="A real test scan labelled ${esc(c)}">` : `<div class="noimg">No example scan</div>`}
      <figcaption>A real OCT scan from the test set, labelled ${esc(info.display_name)}</figcaption></figure>
    <div class="cx-body">
      <div class="cx-head"><div><h3>${esc(info.display_name)}</h3><div class="full">${esc(info.full_name)}</div></div>
        <span class="badge ${i.urgency_of_class[c]}">${u.icon} ${u.label}</span></div>
      <p>${esc(info.what_it_is)}</p>
      <div class="cx-art">${condArt(c)}</div>
      <p class="cx-oct"><b>On OCT:</b> ${esc(info.what_it_looks_like_on_oct)}</p>
      <button class="btn sm" id="cx-try">Analyse this scan →</button>
    </div>`;
  panel.classList.remove("swap"); void panel.offsetWidth; panel.classList.add("swap");
  $("#cx-try").addEventListener("click", () => sample ? analyseSample(sample) : go("analyse"));
}

/* ---------- the clinic monitor: one unseen test scan per class, analysed live ---------- */
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const clinic = { token: 0, items: [] };

function startClinic() {
  if (state.heroFor === state.model || !state.samples.length) return;
  state.heroFor = state.model;
  const token = ++clinic.token, model = state.model;
  clinic.items = [];
  (async () => {   // one example per class, preferring a correct prediction
    for (const c of ["DME", "CNV", "DRUSEN", "NORMAL"]) {
      let fallback = null;
      for (const s of state.samples.filter((x) => x.label === c).slice(0, 3)) {
        try {
          const res = await predictBlob(await (await fetch(s.url)).blob(), s.file, model);
          if (token !== clinic.token) return;
          if (res.predicted_class === s.label && res.looks_like_oct) { fallback = null; clinic.items.push({ s, res }); break; }
          fallback = fallback || { s, res };
        } catch (_) { /* try the next one */ }
      }
      if (fallback) clinic.items.push(fallback);
    }
    if (!clinic.items.length && token === clinic.token) $("#scr-scan").innerHTML = `<div class="scr-empty">Example unavailable</div>`;
  })();
  (async () => {   // play them in a loop while the home page is visible
    let k = 0;
    while (token === clinic.token) {
      if (!clinic.items.length || state.page !== "home" || document.hidden) { await sleep(300); continue; }
      await playScan(clinic.items[k % clinic.items.length], token);
      k++;
    }
  })();
}

async function playScan({ s, res }, token) {
  const i = state.info, c = res.predicted_class, u = URGENCY[res.urgency];
  const box = $("#scr-scan"), status = $("#scr-status");
  const old = $(".scr-frame", box);
  if (old) { old.classList.add("out"); await sleep(600); }
  if (token !== clinic.token) return;
  const top = [...i.classes].sort((a, b) => res.probabilities[b] - res.probabilities[a]);
  box.innerHTML = `<div class="scr-frame">
      <img src="${res.scan_png}" alt="Unseen test scan (dataset label ${esc(s.label)})">
      <img class="heat" src="${res.heatmaps[c]}" alt="" style="opacity:.8;clip-path:inset(0 100% 0 0)">
      <span class="sweep"></span>
      <div class="scr-card">
        <div class="hc-top"><span class="hc-class">${esc(i.condition_info.classes[c].display_name)} <span class="conf">0%</span></span>
          <span class="badge sm ${res.urgency}">${u.icon} ${u.label}</span></div>
        ${top.map((k) => `<div class="mini-bar"><span>${esc(k)}</span><span class="bar-track"><span class="bar-fill" style="width:0;background:${CLASS_COLOR[k]}" data-w="${(100 * res.probabilities[k]).toFixed(1)}"></span></span><span>${pct(res.probabilities[k], 0)}</span></div>`).join("")}
        <div class="lbl">Dataset label: ${esc(s.label)} · heatmap for ${esc(c)}</div>
      </div></div>`;
  $("#scr-file").textContent = `unseen test scan · ${s.file}`;
  status.classList.remove("done");
  status.textContent = "analysing…";
  const heat = $(".heat", box), sweep = $(".sweep", box), card = $(".scr-card", box);
  if (!reduceMotion) {
    sweep.classList.add("on");
    const t0 = performance.now(), dur = 2100;
    await new Promise((resolve) => {
      const step = (t) => {
        const p = Math.min(1, (t - t0) / dur);
        const e = p < 0.5 ? 2 * p * p : 1 - Math.pow(2 - 2 * p, 2) / 2;
        sweep.style.left = `${e * 100}%`;
        heat.style.clipPath = `inset(0 ${100 - e * 100}% 0 0)`;
        if (p < 1 && token === clinic.token) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
    sweep.classList.remove("on");
  }
  heat.style.clipPath = "none";
  status.textContent = `done · ${fmt(res.latency_ms.model, 0)} ms`;
  status.classList.add("done");
  card.classList.add("in");
  requestAnimationFrame(() => $$(".bar-fill[data-w]", card).forEach((b) => (b.style.width = `${b.dataset.w}%`)));
  countTo($(".conf", card), res.confidence, (v) => pct(v, 0), 900);
  await sleep(5200);
}

function initParallax() {
  const el = $("#clinic");
  if (!el || reduceMotion) return;
  const layers = $$(".layer[data-depth]", el);
  el.addEventListener("mousemove", (e) => {
    const b = el.getBoundingClientRect();
    const x = (e.clientX - b.left) / b.width - 0.5, y = (e.clientY - b.top) / b.height - 0.5;
    layers.forEach((l) => {
      const d = +l.dataset.depth;
      l.style.transform = `translate(${(-x * d * 14).toFixed(1)}px, ${(-y * d * 8).toFixed(1)}px)`;
    });
  });
  el.addEventListener("mouseleave", () => layers.forEach((l) => (l.style.transform = "")));
}

/* ---------- count-up numbers and scroll reveals ---------- */
const COUNT_FMT = { int: (v) => int(Math.round(v)), pct: (v) => pct(v), auc: (v) => fmt(v), ms: (v) => `${Math.round(v)} ms` };

function countTo(el, target, f, dur = 1200) {
  if (!el) return;
  if (reduceMotion) { el.textContent = f(target); return; }
  const t0 = performance.now();
  const step = (t) => {
    const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
    el.textContent = f(target * e);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

let revealObserver = null;
function observeReveals() {
  if (!("IntersectionObserver" in window)) { $$(".reveal").forEach((e) => e.classList.add("shown")); return; }
  revealObserver = revealObserver || new IntersectionObserver((entries) => entries.forEach((en) => {
    if (!en.isIntersecting) return;
    en.target.classList.add("shown");
    const n = $("[data-count]", en.target);
    if (n && !n.dataset.done) { n.dataset.done = "1"; countTo(n, +n.dataset.count, COUNT_FMT[n.dataset.fmt]); }
    revealObserver.unobserve(en.target);
  }), { threshold: 0.15 });
  $$(".reveal:not(.shown)").forEach((e) => revealObserver.observe(e));
}

/* ======================= analyse ======================= */
function initUpload() {
  const drop = $("#drop"), input = $("#file");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { if (input.files[0]) analyse(input.files[0], input.files[0].name); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) analyse(f, f.name); });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((it) => it.type.startsWith("image/"));
    if (item) analyse(item.getAsFile(), "pasted image");
  });
  $("#show-labels").addEventListener("change", renderSampleStrip);
  $("#clear-sel").addEventListener("click", clearAnalysis);
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.page === "analyse" && state.last) clearAnalysis(); });
}

// back to the empty state: no selected scan, no result, no file
function clearAnalysis() {
  state.runId++;                 // a running analysis will not draw its result
  state.last = null;
  $("#file").value = "";
  $$(".sample").forEach((x) => x.classList.remove("active"));
  const box = $("#result");
  box.classList.add("empty");
  box.innerHTML = `<div class="empty-state" id="empty-state">${mascotSvg()}<p>Upload a scan or pick a test scan.</p></div>`;
  $("#education").hidden = true;
  $("#clear-sel").disabled = true;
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
  $$(".sample").forEach((b) => b.addEventListener("click", () => {
    $$(".sample").forEach((x) => x.classList.toggle("active", x === b));
    analyseSample(state.samples[+b.dataset.i]);
  }));
}

async function analyseSample(s) {
  const blob = await (await fetch(s.url)).blob();
  analyse(blob, s.file, s.label);
}

async function predictBlob(blob, name, model = state.model) {
  const fd = new FormData();
  fd.append("file", blob, name);
  fd.append("model", model);
  return api("/api/predict", { method: "POST", body: fd });
}

const STEPS = ["Reading the image", "Cropping borders and resizing to 192 × 192", "Running the CNN", "Computing a heatmap for each class"];

async function analyse(fileOrBlob, name, trueLabel = null) {
  go("analyse");
  setTab("analyse", "single");
  if ($("#result").getBoundingClientRect().top < 60 || $("#result").getBoundingClientRect().top > window.innerHeight * 0.6) scrollToId("result");
  const run = ++state.runId;
  const box = $("#result");
  box.classList.remove("empty");
  $("#education").hidden = true;
  $("#clear-sel").disabled = false;
  box.innerHTML = `<div class="progress-wrap">${mascotSvg("looking")}<h3>Analysing ${esc(name)}</h3>
    <ol class="progress">${STEPS.map((s) => `<li><span class="dot"></span>${esc(s)}</li>`).join("")}</ol></div>`;
  const items = $$(".progress li", box);
  let k = 0;
  const mark = () => items.forEach((li, i) => { li.className = i < k ? "done" : i === k ? "active" : ""; if (i < k) li.firstChild.textContent = "✓"; });
  mark();
  const timer = setInterval(() => { if (k < STEPS.length - 1) { k++; mark(); } }, 380);
  try {
    const res = await predictBlob(fileOrBlob, name);
    clearInterval(timer);
    if (run !== state.runId) return;
    k = STEPS.length; mark();
    await sleep(180);
    if (run !== state.runId) return;
    state.last = { ...res, name, trueLabel };
    state.camClass = res.predicted_class;
    renderResult();
  } catch (err) {
    clearInterval(timer);
    if (run !== state.runId) return;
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
    ? `<p class="small muted">Dataset label: <strong>${esc(r.trueLabel)}</strong> · ${r.trueLabel === cls ? `<span class="mark ok">✓ correct</span>` : `<span class="mark bad">✗ wrong</span>`}</p>` : "";

  const warnings = [];
  if (notOct) warnings.push(`<div class="alert bad"><strong>This doesn't look like a retinal OCT scan</strong> (${r.not_oct_reasons.map(esc).join("; ")}). The result below is probably meaningless. This is a basic check, not a guarantee.</div>`);
  if (r.uncertain) warnings.push(`<div class="alert warn"><strong>Uncertain: needs specialist review.</strong> The model's top answer has ${pct(r.confidence)} probability${r.margin < info.uncertain_rule.margin_below ? `, only ${pct(r.margin)} ahead of the next class` : ""}.</div>`);
  if (r.urgent_by_threshold_only) warnings.push(`<div class="alert info">The most likely class is ${esc(cls)}, but the combined probability of the urgent classes (CNV + DME) is ${pct(r.p_urgent)}, above the safety threshold of ${pct(r.urgent_threshold)}, so the scan is flagged for urgent referral.</div>`);

  const bars = info.classes.map((c) => `
    <button class="bar-row" data-c="${esc(c)}" aria-pressed="${c === state.camClass}" title="Show the heatmap for ${esc(c)}">
      <span><span class="swatch" style="background:${CLASS_COLOR[c]}"></span>${esc(ci[c].display_name)}</span>
      <span class="bar-track"><span class="bar-fill" style="width:0%;background:${CLASS_COLOR[c]}" data-w="${(100 * r.probabilities[c]).toFixed(1)}"></span></span>
      <span class="bar-val">${pct(r.probabilities[c])}</span>
    </button>`).join("");

  $("#result").innerHTML = `
    ${warnings.join("")}
    <div class="${notOct ? "dim" : ""}">
      <div class="res-head">
        <div class="res-who">${mascotSvg(r.urgency === "none" ? "happy" : r.urgency === "urgent" ? "worried" : "")}
          <div>
            <div class="res-class">${esc(ci[cls].display_name)} · ${pct(r.confidence)}</div>
            <div class="res-full">${esc(ci[cls].full_name)}</div>
            <span class="badge pop ${r.urgency}" role="status"><span aria-hidden="true">${u.icon}</span>${u.label}</span>
          </div>
        </div>
        ${gaugeSvg(r.p_urgent, r.urgent_threshold)}
      </div>
      ${trueLine}
      <div class="res-art">${condArt(cls)}<p>Diagram: what ${esc(ci[cls].display_name)} typically looks like in an OCT cross-section (not drawn from this scan).</p></div>
      <div class="bars" role="group" aria-label="Class probabilities (click to change the heatmap)">${bars}</div>
      <div class="viewer-bar">
        <div class="seg" role="group" aria-label="Heatmap view">
          <button data-view="overlay" aria-pressed="${state.view === "overlay"}">Overlay</button>
          <button data-view="compare" aria-pressed="${state.view === "compare"}">Compare</button>
          <button data-view="quad" aria-pressed="${state.view === "quad"}">All classes</button>
        </div>
        <div class="tile-actions"><button class="btn sm" id="print-btn" title="Print or save this result as a PDF">⎙ Print / save PDF</button><button class="btn sm ghost-x" id="clear-res" title="Clear this result (Esc)">✕ Clear</button></div>
      </div>
      <div id="viewer"></div>
      <p class="meta-line"><span>${esc(r.name)} · ${r.image_size[0]}×${r.image_size[1]} px · ${esc(info.model_name)} · ${fmt(r.latency_ms.total, 0)} ms (model ${fmt(r.latency_ms.model, 0)} ms)</span></p>
    </div>`;
  $$(".bar-fill[data-w]").forEach((b, k) => (b.style.transitionDelay = `${0.15 + k * 0.12}s`));
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $$(".bar-fill[data-w]").forEach((b) => (b.style.width = `${b.dataset.w}%`));
    const g = $("#result .gauge .fill");
    if (g) g.style.strokeDashoffset = g.dataset.to;
  }));
  $$(".bar-row").forEach((b) => b.addEventListener("click", () => setCamClass(b.dataset.c)));
  $$(".viewer-bar .seg button").forEach((b) => b.addEventListener("click", () => {
    state.view = b.dataset.view;
    $$(".viewer-bar .seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderViewer();
  }));
  $("#print-btn").addEventListener("click", () => window.print());
  $("#clear-res").addEventListener("click", clearAnalysis);
  renderViewer();
  renderEducation(cls, r.urgency);
}

// how urgent: P(CNV) + P(DME) as a ring, with the referral threshold marked
function gaugeSvg(p, thr) {
  const r = 40, C = 2 * Math.PI * r, col = p >= thr ? "var(--critical)" : "var(--good)";
  const a = 2 * Math.PI * thr, tx = 50 + r * Math.cos(a), ty = 50 + r * Math.sin(a);
  return `<div class="gauge" title="P(urgent) = P(CNV) + P(DME) = ${pct(p)}; referral threshold ${pct(thr)}">
    <svg viewBox="0 0 100 100" aria-hidden="true"><circle class="track" cx="50" cy="50" r="${r}" fill="none" stroke-width="10"/>
      <circle class="fill" cx="50" cy="50" r="${r}" fill="none" stroke="${col}" stroke-width="10" stroke-linecap="round" stroke-dasharray="${C.toFixed(1)}" stroke-dashoffset="${C.toFixed(1)}" data-to="${(C * (1 - p)).toFixed(1)}"/>
      <line class="thr" x1="${(50 + (r - 8) * Math.cos(a)).toFixed(1)}" y1="${(50 + (r - 8) * Math.sin(a)).toFixed(1)}" x2="${(50 + (r + 8) * Math.cos(a)).toFixed(1)}" y2="${(50 + (r + 8) * Math.sin(a)).toFixed(1)}"/></svg>
    <div class="g-txt"><b>${pct(p, 0)}</b><span>urgent</span></div></div>`;
}

function setCamClass(c) {
  state.camClass = c;
  $$(".bar-row").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.c === c)));
  if (state.view === "quad") { state.view = "overlay"; $$(".viewer-bar .seg button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.view === "overlay"))); }
  renderViewer();
}

function renderViewer() {
  const r = state.last, c = state.camClass, v = $("#viewer");
  if (state.view === "quad") {
    v.innerHTML = `<div class="quad">${state.info.classes.map((k) => `
      <button class="quad-item ${k === r.predicted_class ? "top" : ""}" style="--c:${CLASS_COLOR[k]}" data-c="${esc(k)}" title="Open the heatmap for ${esc(k)}">
        <div class="cam" style="width:100%"><img src="${r.scan_png}" alt="" style="width:100%"><img class="layer" src="${r.heatmaps[k]}" alt="Heatmap for ${esc(k)}" style="opacity:${state.opacity}"></div>
        <span class="q-label"><span class="swatch" style="background:${CLASS_COLOR[k]}"></span>${esc(k)} · ${pct(r.probabilities[k])}</span>
      </button>`).join("")}</div>
      <div class="cam-ctl"><span>The heatmap of each class: which regions raised that class's score. Click one to enlarge.</span></div>`;
    $$(".quad-item", v).forEach((b) => b.addEventListener("click", () => setCamClass(b.dataset.c)));
    return;
  }
  const label = `Heatmap for <strong>${esc(c)}</strong> (click a bar to change). Red = regions that most raised this class's score, at coarse resolution.`;
  if (state.view === "overlay") {
    v.innerHTML = `<div class="cam-box"><div class="cam">
        <img src="${r.scan_png}" alt="The analysed scan">
        <img class="layer" id="heat" src="${r.heatmaps[c]}" alt="Grad-CAM heatmap for ${esc(c)}" style="opacity:${state.opacity}">
      </div></div>
      <div class="cam-ctl"><span>${label}</span>
        <label>Opacity <input type="range" id="opacity" min="0" max="1" step="0.05" value="${state.opacity}"></label></div>`;
    $("#opacity").addEventListener("input", (e) => { state.opacity = +e.target.value; $("#heat").style.opacity = state.opacity; });
    return;
  }
  // compare: drag a divider between the original scan (left) and the heatmap (right)
  v.innerHTML = `<div class="cam-box"><div class="cam compare" id="cmp">
      <img src="${r.scan_png}" alt="The analysed scan">
      <img class="layer" id="heat" src="${r.heatmaps[c]}" alt="Grad-CAM heatmap for ${esc(c)}" style="opacity:0.85">
      <span class="wipe-label" style="left:8px">Original</span><span class="wipe-label" style="right:8px">Heatmap</span>
      <span class="wipe-line" id="wipe-line"></span><span class="wipe-knob" id="wipe-knob">⇔</span>
    </div></div>
    <div class="cam-ctl"><span>Drag across the scan to compare. ${label}</span>
      <label>Divider <input type="range" id="wipe" min="0" max="100" step="1" value="${state.wipe}"></label></div>`;
  const cmp = $("#cmp");
  const apply = () => {
    $("#heat").style.clipPath = `inset(0 0 0 ${state.wipe}%)`;
    $("#wipe-line").style.left = `calc(${state.wipe}% - 1px)`;
    $("#wipe-knob").style.left = `${state.wipe}%`;
    $("#wipe").value = state.wipe;
  };
  const fromEvent = (e) => {
    const b = cmp.getBoundingClientRect();
    state.wipe = Math.round(Math.max(0, Math.min(100, ((e.clientX - b.left) / b.width) * 100)));
    apply();
  };
  let dragging = false;
  cmp.addEventListener("pointerdown", (e) => { dragging = true; cmp.setPointerCapture(e.pointerId); fromEvent(e); });
  cmp.addEventListener("pointermove", (e) => { if (dragging) fromEvent(e); });
  cmp.addEventListener("pointerup", () => (dragging = false));
  $("#wipe").addEventListener("input", (e) => { state.wipe = +e.target.value; apply(); });
  apply();
}

function renderEducation(cls, urgency) {
  const all = state.info.condition_info;
  const c = all.classes[cls];
  const reviewed = all.reviewed_by && all.reviewed_on;
  $("#education").hidden = false;
  $("#education").innerHTML = `
    <summary><span class="label">Learn</span> About ${esc(c.full_name)}</summary>
    ${reviewed ? "" : `<p class="alert warn small">Draft text: not yet checked by a person against its sources.</p>`}
    <dl>
      <dt>What it is</dt><dd>${esc(c.what_it_is)}</dd>
      <dt>What it looks like on OCT</dt><dd>${esc(c.what_it_looks_like_on_oct)}</dd>
      <dt>Why it matters</dt><dd>${esc(c.why_it_matters)}</dd>
      <dt>What to do</dt><dd>${esc(c.advice)}${urgency === "urgent" && c.urgency !== "urgent" ? " Because this scan was flagged as possibly urgent, see an eye specialist promptly." : ""}</dd>
      <dt>Sources</dt><dd>${(c.sources || []).map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.name)}</a>`).join("<br>")}</dd>
    </dl>
    <p class="small muted">Educational information only, not medical advice. This tool cannot diagnose anything.${reviewed ? ` Text reviewed by ${esc(all.reviewed_by)} on ${esc(all.reviewed_on)}.` : ""}</p>`;
}

/* ======================= gallery ======================= */
function initGallery() {
  $("#run-gallery").addEventListener("click", runGallery);
  $("#f-class").innerHTML = `<option value="">all</option>` + ["CNV", "DME", "DRUSEN", "NORMAL"].map((c) => `<option>${c}</option>`).join("");
  $("#f-class").addEventListener("change", renderGallery);
  $("#f-result").addEventListener("change", renderGallery);
}

async function runGallery() {
  const btn = $("#run-gallery");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>Running on ${state.samples.length} scans…`;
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
    <div class="pill">Batch time <b>${(g.batch_ms / 1000).toFixed(1)} s</b></div>`;
  const fc = $("#f-class").value, fr = $("#f-result").value;
  const shown = res.filter((r) => (!fc || r.label === fc) &&
    (!fr || (fr === "correct" && r.correct) || (fr === "wrong" && !r.correct) || (fr === "uncertain" && r.uncertain)));
  $("#gallery").innerHTML = shown.map((r) => `
    <button class="g-item ${r.correct ? "ok" : "bad"}" data-file="${esc(r.file)}">
      <img src="${esc(r.url)}" alt="Test scan, dataset label ${esc(r.label)}" loading="lazy">
      <div class="g-body">
        <div><span class="mark ${r.correct ? "ok" : "bad"}">${r.correct ? "✓" : "✗"}</span> predicted <strong>${esc(r.predicted_class)}</strong> ${pct(r.confidence, 0)}</div>
        <div class="muted">true ${esc(r.label)} → ${URGENCY[r.urgency].label.toLowerCase()}</div>
        ${r.uncertain ? `<span class="tagline">uncertain</span>` : ""}${!r.looks_like_oct ? ` <span class="tagline">flagged not OCT</span>` : ""}
      </div>
    </button>`).join("") || `<p class="muted">No scans match the filter.</p>`;
  $$(".g-item").forEach((b) => b.addEventListener("click", () => {
    const s = state.samples.find((x) => x.file === b.dataset.file);
    if (s) analyseSample(s);
  }));
}

/* ======================= charts ======================= */
/* One generic line chart (single y axis) with a hover crosshair and tooltip. */
function lineChart(el, o) {
  const W = o.width || 520, H = o.height || 260, L = 44, R = 12, T = 12, B = 38;
  const [x0, x1] = o.xDomain, [y0, y1] = o.yDomain;
  const x = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
  const y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const clampY = (v) => Math.max(y0, Math.min(y1, v));
  let g = "";
  for (const t of o.yTicks) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${o.yFmt(t)}</text>`;
  for (const t of o.xTicks) g += `<text x="${x(t)}" y="${H - B + 15}" text-anchor="middle">${o.xFmt(t)}</text>`;
  g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${y(y0)}" y2="${y(y0)}"/>`;
  g += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${esc(o.xLabel)}</text>`;
  for (const h of o.hlines || []) g += `<line x1="${L}" x2="${W - R}" y1="${y(h.y)}" y2="${y(h.y)}" stroke="${h.color}" stroke-dasharray="4 4" stroke-width="1.5"/>`;
  for (const s of o.series) {
    const d = s.xs.map((xv, i) => `${i ? "L" : "M"}${x(xv).toFixed(1)},${y(clampY(s.ys[i])).toFixed(1)}`).join("");
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
  }
  for (const vl of o.vlines || []) {
    g += `<line x1="${x(vl.x)}" x2="${x(vl.x)}" y1="${T}" y2="${y(y0)}" stroke="${vl.color}" stroke-width="${vl.width || 1.5}" ${vl.dash ? `stroke-dasharray="${vl.dash}"` : ""}/>`;
    if (vl.label) g += `<text x="${x(vl.x) + 4}" y="${T + 10}" style="fill:${vl.color}">${esc(vl.label)}</text>`;
  }
  g += `<line class="xhair" x1="0" x2="0" y1="${T}" y2="${y(y0)}" stroke="var(--ink-3)" stroke-width="1" visibility="hidden"/>`;
  g += o.series.map((s, i) => `<circle class="hdot" data-i="${i}" r="4" fill="var(--surface)" stroke="${s.color}" stroke-width="2" visibility="hidden"/>`).join("");
  g += `<rect class="hit" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent" ${o.onClick ? `style="cursor:pointer"` : ""}/>`;
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(o.label)}">${g}</svg>`;
  const svg = $("svg", el), tip = $("#tooltip"), xs = o.series[0].xs;
  const nearest = (e) => {
    const b = svg.getBoundingClientRect();
    const sx = (e.clientX - b.left) * (W / b.width);
    let best = 0;
    xs.forEach((xv, i) => { if (Math.abs(x(xv) - sx) < Math.abs(x(xs[best]) - sx)) best = i; });
    return best;
  };
  const hit = $(".hit", svg);
  hit.addEventListener("mousemove", (e) => {
    const i = nearest(e), xv = xs[i];
    const xh = $(".xhair", svg);
    xh.setAttribute("x1", x(xv)); xh.setAttribute("x2", x(xv)); xh.setAttribute("visibility", "visible");
    $$(".hdot", svg).forEach((c) => {
      const s = o.series[+c.dataset.i];
      c.setAttribute("cx", x(xv)); c.setAttribute("cy", y(clampY(s.ys[i]))); c.setAttribute("visibility", "visible");
    });
    tip.hidden = false;
    tip.innerHTML = o.tip(i);
    tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - 240)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  hit.addEventListener("mouseleave", () => {
    tip.hidden = true;
    $(".xhair", svg).setAttribute("visibility", "hidden");
    $$(".hdot", svg).forEach((c) => c.setAttribute("visibility", "hidden"));
  });
  if (o.onClick) hit.addEventListener("click", (e) => o.onClick(xs[nearest(e)]));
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
  return { svg: `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(opts.label || "ROC curve")}">${g}</svg>`, x, y, W, H };
}

function attachRocHover(container, series, geo) {
  const svg = $("svg", container), dot = $(".hover-dot", svg), tip = $("#tooltip");
  $(".hit", svg).addEventListener("mousemove", (e) => {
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
    tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - 300)}px`; tip.style.top = `${e.clientY + 14}px`;
  });
  $(".hit", svg).addEventListener("mouseleave", () => { tip.hidden = true; dot.setAttribute("visibility", "hidden"); });
}

/* ======================= results ======================= */
function initReport() {
  $$("#page-results .page-head .seg button").forEach((b) => b.addEventListener("click", () => {
    state.level = b.dataset.level;
    $$("#page-results .page-head .seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    state.drill = null;
    drillReset();
    renderReport();
    if (state.tp) renderExplorer();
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
  $("#report-title").textContent = `Results: ${info.model_name}`;
  $("#report-sub").textContent = `Test set used once: ${int(info.metrics.n_test_images)} scans from ${info.metrics.n_test_patients} patients (${cl.n_cases} cases). 95% confidence intervals from 1,000 resamples of patients.`;
  $("#level-note").textContent = state.level === "case"
    ? "Per case: all scans of one patient with the same label form one case (about one eye at one visit), and each case counts once. Closer to how referral works: a patient is referred, not a scan."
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
  ].join("") + `<div class="tile"><div class="lbl">Missed urgent ${state.level === "case" ? "cases" : "scans"}</div><div class="val">${int(m.urgent.missed_urgent)}</div><div class="ci">of ${int(m.urgent.n_urgent)} urgent · threshold ${fmt(m.urgent.threshold)}</div></div>`;

  // Targets in both views, and say when the 95% CI reaches below the target:
  // a point estimate just above a target is not evidence that the target is met.
  const t = [["accuracy", m.acc, 0.95, "acc"], ["balanced accuracy", m.balanced_acc, 0.93, "bal_acc"],
             ["urgent sensitivity", m.urgent.sensitivity, TARGET_SENS, "urgent_sensitivity"]];
  if ($("#targets")) $("#targets").innerHTML = `<span>Plan targets (${state.level === "case" ? "per case" : "per scan"}):</span>` + t.map(([n, v, x, k]) => {
    const lo = ci[k] ? ci[k][0] : null;
    const note = v >= x && lo !== null && lo < x ? ` · CI lower end ${pct(lo)} is below the target` : "";
    return `<span class="target ${v >= x ? "met" : "not"}">${v >= x ? "✓ met" : "✗ not met"}: ${n} ${pct(v)} (target ≥ ${pct(x, 0)})${note}</span>`;
  }).join("");
  ensureTestPreds().then(renderOutcome).catch((err) => { if ($("#outcome")) $("#outcome").innerHTML = `<p class="muted">Test predictions are not available (${esc(err.message)}).</p>`; });
  renderConfusion(m.confusion);
  renderRoc(m);
  renderPerClass(m);
  renderCurves();
  const f = info.figures;
  $("#fig-calibration").src = f.calibration || "";
  $("#fig-calibration").closest(".card").hidden = !f.calibration;
  $("#fig-gradcam").src = f.gradcam_grid || "";
  $("#fig-gradcam").closest(".card").hidden = !f.gradcam_grid;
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
      const bg = `rgba(194,64,107,${(0.04 + 0.9 * share).toFixed(3)})`;
      const ink = share > 0.6 ? "#fff" : "var(--ink)";
      const pressed = state.drill && state.drill[0] === i && state.drill[1] === j;
      return `<td class="cell"><button style="background:${bg};color:${ink}" data-i="${i}" data-j="${j}" aria-pressed="${pressed}" title="true ${esc(classes[i])}, predicted ${esc(classes[j])}: ${v} (${pct(share)}). Click to see them.">${int(v)}<small>${pct(share)}</small></button></td>`;
    }).join("")}</tr>`;
  }).join("");
  $("#confusion").innerHTML = `<table class="data cm"><thead><tr><th>true ↓ / predicted →</th>${classes.map((c) => `<th style="text-align:center">${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`;
  $$("#confusion button").forEach((b) => b.addEventListener("click", () => openDrill(+b.dataset.i, +b.dataset.j)));
}

function renderRoc(m) {
  if (!$("#roc")) return;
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
  if (!$("#per-class")) return;
  const ci = m.ci95 || {};
  const rows = Object.entries(m.per_class).map(([c, v]) => `<tr><td><span class="swatch" style="background:${CLASS_COLOR[c]}"></span>${esc(c)}</td>
    <td>${pct(v.sensitivity)}</td><td>${ci["sensitivity_" + c] ? `${pct(ci["sensitivity_" + c][0])} – ${pct(ci["sensitivity_" + c][1])}` : "–"}</td>
    <td>${pct(v.specificity)}</td><td>${pct(v.precision)}</td><td>${fmt(v.f1)}</td><td>${fmt(v.auc)}</td><td>${int(v.support)}</td></tr>`).join("");
  $("#per-class").innerHTML = `<table class="data"><thead><tr><th>class</th><th>sensitivity</th><th>95% CI</th><th>specificity</th><th>precision</th><th>F1</th><th>ROC-AUC</th><th>${state.level === "case" ? "cases" : "scans"}</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderCurves() {
  const h = state.info.history || [];
  const el = $("#curves");
  if (!h.length) { el.innerHTML = `<p class="muted">No training history in this export.</p>`; return; }
  const ep = h.map((r) => r.epoch);
  const has = (k) => h.every((r) => r[k] != null);
  const vl = has("ema_val_loss") ? "ema_val_loss" : "val_loss";
  const va = has("ema_val_acc") ? "ema_val_acc" : "val_acc";
  const vb = has("ema_val_bal_acc") ? "ema_val_bal_acc" : "val_bal_acc";
  const ema = vl.startsWith("ema");
  const xT = ep.length > 12 ? ep.filter((e) => e % 5 === 0 || e === 1) : ep;
  el.innerHTML = `<div class="curves-wrap"><div><div class="chart-title">Loss</div><div id="c-loss"></div>
      <div class="legend"><span><span class="line" style="border-color:var(--ink-3)"></span>training (augmented)</span><span><span class="line" style="border-color:var(--accent)"></span>validation${ema ? " (EMA weights)" : ""}</span></div></div>
    <div><div class="chart-title">Validation accuracy${ema ? " (EMA weights)" : ""}</div><div id="c-acc"></div>
      <div class="legend"><span><span class="line" style="border-color:var(--accent)"></span>accuracy</span><span><span class="line" style="border-color:var(--series-2)"></span>balanced accuracy</span></div></div></div>`;
  const losses = h.flatMap((r) => [r.train_loss, r[vl]]);
  const lmax = Math.ceil(Math.max(...losses) * 10) / 10;
  lineChart($("#c-loss"), {
    width: 320, height: 230, label: "Training and validation loss per epoch",
    xDomain: [ep[0], ep[ep.length - 1]], yDomain: [0, lmax], xTicks: xT, yTicks: [0, lmax / 2, lmax].map((v) => +v.toFixed(2)),
    xFmt: (v) => v, yFmt: (v) => v.toFixed(1), xLabel: "epoch",
    series: [{ xs: ep, ys: h.map((r) => r.train_loss), color: "var(--ink-3)" }, { xs: ep, ys: h.map((r) => r[vl]), color: "var(--accent)" }],
    tip: (i) => `epoch ${ep[i]} · train ${fmt(h[i].train_loss)} · validation ${fmt(h[i][vl])}`,
  });
  const accs = h.flatMap((r) => [r[va], r[vb]]);
  const amin = Math.max(0, Math.floor(Math.min(...accs) * 10) / 10);
  lineChart($("#c-acc"), {
    width: 320, height: 230, label: "Validation accuracy per epoch",
    xDomain: [ep[0], ep[ep.length - 1]], yDomain: [amin, 1], xTicks: xT, yTicks: [amin, (amin + 1) / 2, 1],
    xFmt: (v) => v, yFmt: (v) => pct(v, 0), xLabel: "epoch",
    series: [{ xs: ep, ys: h.map((r) => r[va]), color: "var(--accent)" }, { xs: ep, ys: h.map((r) => r[vb]), color: "var(--series-2)" }],
    tip: (i) => `epoch ${ep[i]} · accuracy ${pct(h[i][va])} · balanced ${pct(h[i][vb])}`,
  });
}

function renderModelCard() {
  const i = state.info;
  const rows = [
    ["Architecture", `${i.arch} (${i.pretrained ? "ImageNet-pretrained" : "trained from scratch, no pretrained weights"})`],
    ["Parameters", `${(i.num_params / 1e6).toFixed(2)} M`],
    ["Input", `${i.in_channels}-channel grayscale, scan resized to 192×192, evaluated at ${i.eval_size} px${i.tta ? " with flip averaging" : ""}`],
    ["Training", `${i.epochs} epochs${i.train_time_min ? `, ${fmt(i.train_time_min, 0)} min on a laptop RTX 5050` : ""}`],
    ["Weights used", i.weights === "ema" ? "exponential moving average (EMA)" : "raw"],
    ["Calibration", `temperature ${fmt(i.temperature)} (fitted on validation)`],
    ["Urgent threshold", `P(CNV) + P(DME) ≥ ${fmt(i.urgent_threshold)} (chosen on validation for ≥ 97% sensitivity)`],
    ["CPU time per scan", `${fmt(i.inference_ms_cpu, 0)} ms`],
    ["Model file size", `${fmt(i.model_size_mb, 1)} MB`],
    ["Exported", i.exported_at],
  ];
  $("#model-card").innerHTML = `<table class="data">${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td style="text-align:left">${esc(v)}</td></tr>`).join("")}</table>`;
}

/* ---------- test predictions: threshold explorer and drill-down ---------- */
async function ensureTestPreds() {
  if (state.tp && state.tp.model === state.model) return state.tp;
  const model = state.model;
  const raw = await api(`/api/test_predictions?model=${encodeURIComponent(model)}`);
  if (model !== state.model) throw new Error("model changed");
  const n = raw.file.length, nc = raw.classes.length;
  const argmax = (p) => p.reduce((b, v, k) => (v > p[b] ? k : b), 0);
  const image = raw.probs.map((p, i) => ({ idx: [i], p, true: raw.true[i], pred: argmax(p), pu: p[0] + p[1], file: raw.file[i], patient: raw.patient[i] }));
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const key = `${raw.patient[i]}|${raw.true[i]}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  }
  const cases = [...groups.values()].map((idx) => {
    const p = Array.from({ length: nc }, (_, k) => idx.reduce((a, i) => a + raw.probs[i][k], 0) / idx.length);
    const i0 = idx[0];
    return { idx, p, true: raw.true[i0], pred: argmax(p), pu: p[0] + p[1], file: raw.file[i0], patient: raw.patient[i0] };
  });
  state.tp = { model, classes: raw.classes, image, case: cases };
  return state.tp;
}

function explorerError(err) {
  if (err.message === "model changed") return;
  $("#explorer").innerHTML = `<p class="muted">Test predictions are not available for this model (${esc(err.message)}).</p>`;
}

function urgentStats(items, thr) {
  let tp = 0, fn = 0, fp = 0, tn = 0;
  for (const it of items) {
    const urgent = it.true <= 1, flag = it.pu >= thr;
    if (urgent) flag ? tp++ : fn++; else flag ? fp++ : tn++;
  }
  return { tp, fn, fp, tn, sens: tp / (tp + fn || 1), spec: tn / (tn + fp || 1), refer: (tp + fp) / (items.length || 1), n: items.length };
}

function renderExplorer() {
  if (!state.tp) return;
  const lvl = state.level, items = state.tp[lvl], i = state.info;
  const valThr = lvl === "case" ? (i.urgent_threshold_case ?? i.urgent_threshold) : i.urgent_threshold;
  const thr = state.exThr[lvl] ?? valThr;
  const unit = lvl === "case" ? "cases" : "scans";
  const grid = Array.from({ length: 199 }, (_, k) => (k + 1) / 200);
  const curve = grid.map((t) => urgentStats(items, t));
  // illustration only: the highest threshold that would reach the target on the TEST set
  let need = null;
  for (let k = grid.length - 1; k >= 0; k--) if (curve[k].sens >= TARGET_SENS) { need = { t: grid[k], s: curve[k] }; break; }
  const s = urgentStats(items, thr), sv = urgentStats(items, valThr);

  $("#explorer").innerHTML = `<div class="explorer">
    <div>
      <div id="ex-chart"></div>
      <div class="legend"><span><span class="line" style="border-color:var(--accent)"></span>sensitivity (urgent ${unit} caught)</span>
        <span><span class="line" style="border-color:var(--series-2)"></span>specificity (non-urgent ${unit} not referred)</span>
        <span><span class="dash"></span>97% sensitivity target</span><span><span class="line" style="border-color:var(--critical)"></span>threshold</span></div>
    </div>
    <div>
      <div class="ex-ctl"><label for="ex-range" class="small muted">Threshold</label>
        <input type="range" id="ex-range" min="0.005" max="0.995" step="0.005" value="${thr}" aria-label="Urgent referral threshold">
        <span class="ex-thr" id="ex-thr"></span></div>
      <div class="ex-cells" id="ex-cells"></div>
      <div class="ex-buttons" style="margin-top:10px">
        <button class="btn sm" id="ex-reset">Back to the validation threshold (${fmt(valThr)})</button>
      </div>
      <div class="ex-note">
        <strong>Illustration only.</strong> The real threshold (${fmt(valThr)}) was fixed on the validation set before the test set was opened.
        At it, ${int(sv.fn)} of ${int(sv.tp + sv.fn)} urgent ${unit} are missed (sensitivity ${pct(sv.sens)}).
        ${sv.sens < TARGET_SENS && need ? `On this test set, reaching 97% sensitivity would take a threshold of about ${fmt(need.t, 2)}, with specificity ${pct(need.s.spec)}. Choosing it here would be tuning on the test set, so the reported result stays at the validation threshold.` : ""}
      </div>
    </div></div>`;

  const update = (t) => {
    state.exThr[lvl] = t;
    const st = urgentStats(items, t);
    $("#ex-thr").textContent = fmt(t, 3);
    $("#ex-range").value = t;
    $("#ex-cells").innerHTML = `
      <div class="ex-cell"><div class="lbl">Sensitivity</div><div class="val">${pct(st.sens)}</div><div class="sub">target ≥ 97%</div></div>
      <div class="ex-cell"><div class="lbl">Specificity</div><div class="val">${pct(st.spec)}</div><div class="sub">&nbsp;</div></div>
      <div class="ex-cell ${st.fn ? "bad" : ""}"><div class="lbl">Missed urgent ${unit}</div><div class="val">${int(st.fn)}</div><div class="sub">of ${int(st.tp + st.fn)} urgent</div></div>
      <div class="ex-cell"><div class="lbl">False alarms</div><div class="val">${int(st.fp)}</div><div class="sub">of ${int(st.fp + st.tn)} non-urgent · ${pct(st.refer, 0)} referred</div></div>`;
    lineChart($("#ex-chart"), {
      width: 560, height: 270, label: "Sensitivity and specificity against the urgent threshold",
      xDomain: [0, 1], yDomain: [0, 1], xTicks: [0, 0.2, 0.4, 0.6, 0.8, 1], yTicks: [0, 0.25, 0.5, 0.75, 1],
      xFmt: (v) => v.toFixed(1), yFmt: (v) => pct(v, 0), xLabel: "threshold on P(CNV) + P(DME)",
      series: [{ xs: grid, ys: curve.map((c) => c.sens), color: "var(--accent)" }, { xs: grid, ys: curve.map((c) => c.spec), color: "var(--series-2)" }],
      hlines: [{ y: TARGET_SENS, color: "var(--ink-3)" }],
      vlines: [{ x: valThr, color: "var(--ink-3)", dash: "3 3", width: 1, label: "" }, { x: t, color: "var(--critical)", width: 2 }],
      tip: (k) => `threshold ${fmt(grid[k], 3)} · sensitivity ${pct(curve[k].sens)} · specificity ${pct(curve[k].spec)} · missed ${curve[k].fn}`,
      onClick: (xv) => update(xv),
    });
  };
  $("#ex-range").addEventListener("input", (e) => update(+e.target.value));
  $("#ex-reset").addEventListener("click", () => update(valThr));
  update(thr);
}

function drillReset() {
  $("#drill").innerHTML = `<span class="label">Scans</span><div class="drill-empty"><p class="muted">Click a cell of the confusion matrix to see its scans, for example true CNV predicted DRUSEN.</p></div>`;
}

async function openDrill(ti, pj) {
  state.drill = [ti, pj];
  $$("#confusion button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === ti && +b.dataset.j === pj)));
  const box = $("#drill");
  box.innerHTML = `<p class="muted"><span class="spinner"></span>Loading…</p>`;
  if (window.innerWidth < 900) box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  let tp;
  try { tp = await ensureTestPreds(); } catch (err) { box.innerHTML = `<p class="muted">Test predictions are not available (${esc(err.message)}).</p>`; return; }
  const lvl = state.level, unit = lvl === "case" ? "cases" : "scans";
  const classes = tp.classes;
  const items = tp[lvl].filter((it) => it.true === ti && it.pred === pj).sort((a, b) => b.p[pj] - a.p[pj]);
  const avail = state.info.dataset_available;
  const limit = state.drillAll ? items.length : 24;
  const right = ti === pj;
  const shown = items.slice(0, limit);
  box.innerHTML = `
    <div class="card-head"><div>
      <h3>${int(items.length)} ${unit}: true <span class="swatch" style="background:${CLASS_COLOR[classes[ti]]}"></span>${esc(classes[ti])}, predicted <span class="swatch" style="background:${CLASS_COLOR[classes[pj]]}"></span>${esc(classes[pj])} ${right ? `<span class="mark ok">✓</span>` : `<span class="mark bad">✗</span>`}</h3>
      <p class="muted small">Sorted by the model's confidence in ${esc(classes[pj])}. ${avail ? "Click one to analyse it." : "Thumbnails appear when the dataset folder is on this computer."}${lvl === "case" ? " Each case shows its first scan." : ""}</p>
    </div><button class="btn sm" id="drill-close">Close</button></div>
    <div class="drill-grid">${shown.map((it, k) => `
      <button class="drill-item" data-k="${k}" ${avail ? "" : "disabled"}>
        ${avail ? `<img src="/api/scan?file=${encodeURIComponent(it.file)}&w=240" alt="Test scan ${esc(it.file)}" loading="lazy">` : `<div class="noimg">${esc(it.file.split("/").pop())}</div>`}
        <div class="d-body">${esc(classes[pj])} ${pct(it.p[pj], 0)} · ${esc(classes[ti])} ${pct(it.p[ti], 0)}<br><span class="muted">patient ${esc(it.patient)}${lvl === "case" ? ` · ${it.idx.length} scan${it.idx.length > 1 ? "s" : ""}` : ""}</span></div>
      </button>`).join("") || `<p class="muted">None.</p>`}</div>
    ${items.length > limit ? `<p style="margin-top:10px"><button class="btn sm" id="drill-more">Show all ${int(items.length)}</button></p>` : ""}`;
  $("#drill-close").addEventListener("click", () => { drillReset(); state.drill = null; $$("#confusion button").forEach((b) => b.setAttribute("aria-pressed", "false")); });
  $("#drill-more")?.addEventListener("click", () => { state.drillAll = true; openDrill(ti, pj).then(() => (state.drillAll = false)); });
  if (avail) $$(".drill-item", box).forEach((b) => b.addEventListener("click", async () => {
    const it = shown[+b.dataset.k];
    const blob = await (await fetch(`/api/scan?file=${encodeURIComponent(it.file)}`)).blob();
    analyse(blob, it.file.split("/").pop(), classes[it.true]);
  }));
}

/* ======================= how it works ======================= */
function archSvg(info) {
  const w = info.model_kwargs?.width || 64, s = info.eval_size || 192;
  const boxes = [
    { t: "Input", a: `1 × ${s}²`, h: 92, c: "#fff4f7" },
    { t: "Stem", a: `3 conv · ${w} ch`, b: `${s / 2}²`, h: 84, c: "#fde3eb" },
    { t: "Stage 1", a: `2 blocks · ${w}`, b: `${s / 2}²`, h: 84, c: "#f9cfdb" },
    { t: "Stage 2", a: `2 blocks · ${2 * w}`, b: `${s / 4}²`, h: 70, c: "#f5b8c9" },
    { t: "Stage 3", a: `2 blocks · ${4 * w}`, b: `${s / 8}²`, h: 56, c: "#ee9fb5" },
    { t: "Stage 4", a: `2 blocks · ${8 * w}`, b: `${s / 16}²`, h: 44, c: "#e2809c" },
    { t: "Pool", a: `avg · ${8 * w}`, h: 36, c: "#c2406b" },
    { t: "Output", a: "4 classes", b: "softmax / T", h: 36, c: "#f5c518" },
  ];
  const bw = 92, gap = 22, W = boxes.length * bw + (boxes.length - 1) * gap, H = 150, mid = 62;
  let g = "";
  boxes.forEach((b, k) => {
    const x = k * (bw + gap), y = mid - b.h / 2;
    const ink = k === 6 ? "#fff" : "#2b2124";
    g += `<rect x="${x}" y="${y}" width="${bw}" height="${b.h}" rx="8" fill="${b.c}" stroke="#e6bfcc"/>`;
    g += `<text x="${x + bw / 2}" y="${mid - 2}" text-anchor="middle" font-size="13" font-weight="700" fill="${ink}">${esc(b.t)}</text>`;
    g += `<text x="${x + bw / 2}" y="${mid + 14}" text-anchor="middle" font-size="10.5" fill="${ink}">${esc(b.a)}</text>`;
    if (b.b) g += `<text x="${x + bw / 2}" y="${mid + 64}" text-anchor="middle" font-size="11" fill="var(--ink-2)">${esc(b.b)}</text>`;
    if (k < boxes.length - 1) g += `<path d="M${x + bw + 4},${mid} h${gap - 10}" stroke="var(--ink-3)" stroke-width="1.6" marker-end="url(#arr)"/>`;
  });
  return `<svg class="arch" viewBox="-2 0 ${W + 4} ${H}" role="img" aria-label="Network diagram: input, stem, four residual stages, pooling, output">
    <defs><marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8z" fill="var(--ink-3)"/></marker></defs>${g}
    <text x="0" y="${H - 6}" font-size="11" fill="var(--ink-3)">Grey labels: size of the feature map. Each block: two 3×3 convolutions with a shortcut connection.</text></svg>`;
}

function renderPipeline() {
  const i = state.info, d = i.data_report, m = i.metrics, cl = m.case_level, tc = i.training_config || {}, sel = i.selection || {};
  const steps = [];
  const step = (title, lead, body, one = false) => steps.push({ title, lead, body, one });

  if (d) {
    const dup = d.duplicates, pc = d.per_class || [];
    const pcs = pc.filter((r) => i.classes.includes(r.class));
    const maxImg = Math.max(...pcs.map((r) => r.images), 1);
    step("Collect: the Kermany OCT dataset",
      `${int(dup.n_images_in)} labelled OCT B-scans from eye centres in the USA and China (Kermany et al., 2018), in four categories.`,
      `<div><div class="big-num">${int(dup.n_images_in)}</div><p class="muted">scans in the download</p></div>
       <div><div class="chart-title">Scans per class after cleaning</div>${pcs.map((r) => `<div class="hbar"><span><span class="swatch" style="background:${CLASS_COLOR[r.class]}"></span>${esc(r.class)}</span>
         <span class="bar-track"><span class="bar-fill" style="width:${(100 * r.images / maxImg).toFixed(1)}%;background:${CLASS_COLOR[r.class]}"></span></span><span class="n">${int(r.images)}</span></div>`).join("")}
         <p class="small muted">The classes are unbalanced, so training draws rarer classes more often.</p></div>`);

    const ex = (dup.examples_label_conflict || [])[0];
    const labelOf = (f) => (f.replace(/\\/g, "/").split("/").find((p) => i.classes.includes(p)) || "?");
    const pair = ex && ex.length >= 2 && i.dataset_available
      ? `<div><div class="chart-title">Example: one image, two labels (both removed)</div><div class="pair">${ex.slice(0, 2).map((f) => `<figure><img src="/api/scan?file=${encodeURIComponent(f)}&w=320" alt="Scan ${esc(f)}" loading="lazy"><figcaption>labelled <strong>${esc(labelOf(f))}</strong></figcaption></figure>`).join("")}</div></div>`
      : `<div class="muted small">Identical images carrying different labels cannot both be right, so all copies were removed.</div>`;
    step("Clean: remove duplicates and contradictions",
      "Perceptual hashing finds identical images saved more than once. Keeping copies would let the same image sit in training and test, and contradictory copies teach the model noise.",
      `<div class="kv">
         <div><b>${int(dup.n_duplicate_groups)}</b><span>groups of duplicates</span></div>
         <div><b>${int(dup.n_images_dropped_extra_copies)}</b><span>extra copies removed</span></div>
         <div><b>${int(dup.n_images_dropped_label_conflict)}</b><span>scans with conflicting labels removed</span></div>
         <div><b>${int(dup.n_images_out)}</b><span>scans kept, of ${int(dup.n_patients_out)} patients</span></div>
       </div>${pair}`);

    const sp = (n) => (d.per_split || []).find((r) => r.split === n) || {};
    const tot = ["train", "val", "test"].reduce((a, n) => a + (sp(n).images || 0), 0) || 1;
    const ov = d.original_split_overlap;
    const cols = { train: "#f5b8c9", val: "#fde3eb", test: "#ffd84d" };
    step("Split by patient, not by image",
      "Many patients have dozens of scans. If one patient's scans land in both training and test, the model can score well by recognising the patient instead of the disease.",
      `<div><div class="chart-title">Our split (every patient in exactly one part)</div>
         <div class="stack">${["train", "val", "test"].map((n) => `<div style="flex:${sp(n).images || 0};background:${cols[n]}" title="${n}: ${int(sp(n).images)} scans, ${int(sp(n).patients)} patients">${n === "val" ? "val" : n} ${pct((sp(n).images || 0) / tot, 0)}</div>`).join("")}</div>
         <p class="small muted">Train ${int(sp("train").images)} scans (${int(sp("train").patients)} patients) · validation ${int(sp("val").images)} (${int(sp("val").patients)}) · test ${int(sp("test").images)} (${int(sp("test").patients)}). Patients who share a duplicate image are kept together too.</p></div>
       <div><div class="chart-title">The dataset's own split leaks patients</div>
         <div class="big-num" style="color:var(--critical)">${int(ov.orig_test_patients_also_in_orig_train)} <span style="font-size:1.1rem;color:var(--ink-2)">of ${int(ov.orig_test_patients)}</span></div>
         <p class="small muted">patients in the original test folder also appear in its training folder (red squares). Results reported on that split are inflated; we did not use it.</p>
         <div class="leak" aria-hidden="true">${Array.from({ length: ov.orig_test_patients }, (_, k) => `<i class="${k < ov.orig_test_patients_also_in_orig_train ? "in" : ""}"></i>`).join("")}</div></div>`);
  }

  step(`Model: a residual CNN built from scratch`,
    `${(i.num_params / 1e6).toFixed(1)} million parameters, no pretrained weights: every filter was learned from these OCT scans. Shortcut connections let a deep network train reliably.`,
    archSvg(i), true);

  const aug = tc.aug || {};
  const chips = [
    tc.epochs && `${tc.epochs} epochs`, tc.batch_size && `batch ${tc.batch_size}`,
    tc.lr && `SGD + Nesterov, learning rate ${tc.lr}, warm-up then cosine decay`,
    tc.label_smoothing && `label smoothing ${tc.label_smoothing}`, tc.weight_decay && `weight decay ${tc.weight_decay}`,
    "class-balanced sampling", tc.ema_decay && `weight averaging (EMA ${tc.ema_decay})`,
    aug.scale && `random crops (${pct(aug.scale[0], 0)}–100% of the scan)`, aug.hflip_p && "horizontal flips (never vertical)",
    aug.max_rotate_deg && `rotation ±${aug.max_rotate_deg}°`, aug.gamma && "brightness, contrast and gamma",
    aug.speckle_p && "speckle noise, like real OCT", aug.blur_p && "slight blur", tc.amp && "mixed precision (bfloat16)",
  ].filter(Boolean);
  step("Train on the GPU",
    `${i.train_time_min >= 1 ? `${fmt(i.train_time_min, 0)} minutes` : "Training"} on a laptop GPU (RTX 5050). Every batch is randomly altered so the model learns the disease, not one particular scan.`,
    `<div class="chips">${chips.map((c) => `<span>${esc(c)}</span>`).join("")}</div>`, true);

  const cands = sel.candidates || [];
  const isSel = (c) => c.weights === sel.weights && c.eval_size === sel.eval_size && c.tta === sel.tta;
  step("Choose on validation only",
    "Every decision was made on the validation patients and frozen before the test set was opened: which weights, which input size, the calibration and the urgent-referral threshold.",
    `<div>${cands.length ? `<table class="data"><thead><tr><th>weights</th><th>size</th><th>flip avg.</th><th>val. accuracy</th><th>val. balanced</th></tr></thead><tbody>
       ${cands.map((c) => `<tr class="${isSel(c) ? "sel" : ""}"><td>${c.weights === "ema" ? "EMA" : "raw"}${isSel(c) ? " ✓ chosen" : ""}</td><td>${c.eval_size}</td><td>${c.tta ? "yes" : "no"}</td><td>${pct(c.acc)}</td><td>${pct(c.bal_acc)}</td></tr>`).join("")}</tbody></table>` : ""}</div>
     <div class="kv">
       <div><b>${fmt(i.temperature)}</b><span>temperature: makes probabilities honest (calibration)</span></div>
       <div><b>${fmt(i.urgent_threshold)}</b><span>urgent threshold: the highest that still caught ≥ 97% of urgent validation scans</span></div>
     </div>`);

  step("Test once",
    `The ${int(m.n_test_images)} test scans of ${m.n_test_patients} patients were used a single time, after everything was frozen.`,
    `<div class="kv">
       <div><b>${pct(m.test_acc)}</b><span>accuracy per scan</span></div>
       <div><b>${pct(m.urgent.sensitivity)}</b><span>urgent scans caught</span></div>
       <div><b>${pct(cl.urgent.sensitivity)}</b><span>urgent cases caught${cl.urgent.sensitivity < TARGET_SENS ? ": below the 97% target" : ""}</span></div>
       <div><b>${fmt(m.urgent.auc)}</b><span>urgent ROC-AUC</span></div>
     </div>
     <div><p>Per case, ${int(cl.urgent.missed_urgent)} of ${int(cl.urgent.n_urgent)} urgent cases would not have been referred urgently.${cl.urgent.missed_urgent ? " Missing urgent cases is the costliest error, and the main reason this remains a research project." : ""}</p>
       <p><a href="#/results">Explore the results →</a></p></div>`);

  step("Explain every prediction",
    "Grad-CAM highlights the regions that raised a class's score. Before testing, the heatmaps were checked for shortcuts such as image borders or padding; the model looks at the retina.",
    `<div><p>On the Analyse page, compare the heatmap of each class side by side, or drag a divider across the scan.</p><p><a href="#/analyse">Try it on a scan →</a></p></div>
     <div class="muted small">The heatmap comes from the network's last stage (${(i.eval_size || 192) / 16} × ${(i.eval_size || 192) / 16} cells), so it is coarse: it shows where the evidence is, not the exact outline of a lesion.</div>`);

  const short = ["Collect", "Clean", "Split", "Model", "Train", "Choose", "Test once", "Explain"];
  const label = (t) => short.find((w) => t.toLowerCase().startsWith(w.toLowerCase().split(" ")[0])) || t.split(/[:,]/)[0];
  state.story = steps;
  $("#story").innerHTML = `
    <div class="steps-bar" role="tablist" aria-label="Project steps">${steps.map((st, k) => `
      <button role="tab" data-k="${k}" aria-selected="${k === 0}"><span class="num">${String(k + 1).padStart(2, "0")}</span>${esc(label(st.title))}</button>`).join("")}
    </div>
    <div class="card story-panel" id="story-panel" role="tabpanel"></div>`;
  $$("#story .steps-bar button").forEach((b) => b.addEventListener("click", () => showStory(+b.dataset.k)));
  showStory(0);
}

function showStory(k) {
  const steps = state.story, n = steps.length, st = steps[k];
  $$("#story .steps-bar button").forEach((b) => b.setAttribute("aria-selected", String(+b.dataset.k === k)));
  $("#story-panel").innerHTML = `
    <div class="story-head">
      <div><span class="label">Step ${String(k + 1).padStart(2, "0")} / ${String(n).padStart(2, "0")}</span><h3>${esc(st.title)}</h3><p class="muted">${esc(st.lead)}</p></div>
      <div class="story-nav"><button class="btn sm" data-d="-1" ${k === 0 ? "disabled" : ""} aria-label="Previous step">←</button><button class="btn sm" data-d="1" ${k === n - 1 ? "disabled" : ""} aria-label="Next step">→</button></div>
    </div>
    <div class="pipe-body ${st.one ? "one" : ""}">${st.body}</div>`;
  $$("#story-panel .story-nav button").forEach((b) => b.addEventListener("click", () => showStory(k + +b.dataset.d)));
  const panel = $("#story-panel");
  panel.classList.remove("swap"); void panel.offsetWidth; panel.classList.add("swap");
}


/* ======================= outcome donut (Results overview) ======================= */
// Every test scan (or case) in exactly one slice. The urgent call uses the threshold that was
// fixed on validation, the same rule as the app, so "missed" and "false alarm" match the tiles.
const OUTCOMES = [
  { key: "ok", label: "Fully right", color: "var(--good)", icon: "✓", note: "Right condition and the right referral decision." },
  { key: "soft", label: "Wrong condition, urgent call right", color: "#b9a3ab", icon: "≈", note: "Wrong label, but referred (or not) exactly as it should have been." },
  { key: "fa", label: "False alarm", color: "var(--warning)", icon: "!", note: "Not urgent, but flagged for urgent referral: an unnecessary visit." },
  { key: "miss", label: "Missed urgent", color: "var(--critical)", icon: "⚠", note: "Urgent (CNV or DME) but not flagged: the costliest mistake." },
];
function outcomeOf(it, thr) {
  const urgent = it.true <= 1, flag = it.pu >= thr;
  if (urgent && !flag) return "miss";
  if (!urgent && flag) return "fa";
  return it.pred === it.true ? "ok" : "soft";
}
function renderOutcome() {
  if (!state.tp || !$("#outcome")) return;
  const lvl = state.level, i = state.info, items = state.tp[lvl];
  const thr = lvl === "case" ? (i.urgent_threshold_case ?? i.urgent_threshold) : i.urgent_threshold;
  const unit = lvl === "case" ? "case" : "scan";
  const groups = Object.fromEntries(OUTCOMES.map((o) => [o.key, []]));
  items.forEach((it) => groups[outcomeOf(it, thr)].push(it));
  const n = items.length || 1;
  $("#oc-unit").textContent = unit;

  const R = 110, W = 42, C = 2 * Math.PI * R, GAP = 3;
  let acc = 0;
  const slices = OUTCOMES.map((o) => {
    const k = groups[o.key].length, frac = k / n, start = acc;
    acc += frac;
    const len = Math.max(0, frac * C - GAP);
    const mid = 2 * Math.PI * (start + frac / 2) - Math.PI / 2;   // for pushing the missed slice out
    const push = o.key === "miss" && k ? `transform: translate(${(Math.cos(mid) * 10).toFixed(1)}px, ${(Math.sin(mid) * 10).toFixed(1)}px)` : "";
    return { o, k, frac, start, len, push };
  });
  const center = (s) => s
    ? `<b style="color:${s.o.color}">${pct(s.frac)}</b><span>${esc(s.o.label)}</span><small>${int(s.k)} ${unit}s</small>`
    : `<b>${pct(groups.ok.length / n)}</b><span>fully right</span><small>of ${int(items.length)} test ${unit}s</small>`;

  $("#outcome").innerHTML = `<div class="oc">
    <div class="oc-chart">
      <svg viewBox="0 0 300 300" role="img" aria-label="Outcome of each test ${unit}: ${slices.map((s) => `${s.o.label} ${pct(s.frac)}`).join(", ")}">
        <g transform="rotate(-90 150 150)">
          <circle cx="150" cy="150" r="${R}" fill="none" stroke="var(--hair)" stroke-width="${W}"/>
          ${slices.map((s, k) => `<circle class="oc-slice" data-k="${k}" cx="150" cy="150" r="${R}" fill="none" stroke="${s.o.color}" stroke-width="${W}"
            stroke-dasharray="0 ${C.toFixed(1)}" data-len="${s.len.toFixed(1)}" stroke-dashoffset="${(-s.start * C).toFixed(1)}"
            data-delay="${(0.15 + k * 0.35).toFixed(2)}s" style="${s.push}" tabindex="0" aria-label="${esc(s.o.label)}: ${int(s.k)} ${unit}s, ${pct(s.frac)}"/>`).join("")}
        </g>
      </svg>
      <div class="oc-center" id="oc-center">${center(null)}</div>
    </div>
    <ul class="oc-legend">${slices.map((s, k) => `
      <li><button data-k="${k}" style="--c:${s.o.color}">
        <span class="oc-sw" aria-hidden="true">${s.o.icon}</span>
        <span class="oc-txt"><b>${esc(s.o.label)}</b><small>${esc(s.o.note)}</small></span>
        <span class="oc-n"><b>${int(s.k)}</b><small>${pct(s.frac)}</small></span>
      </button></li>`).join("")}
      <li class="oc-foot muted small">Urgent call: P(CNV) + P(DME) ≥ ${fmt(thr)}, the threshold fixed on validation. Click a slice to see its ${unit}s.</li>
    </ul>
  </div>
  <div id="oc-list"></div>`;

  const setCenter = (k) => ($("#oc-center").innerHTML = center(k == null ? null : slices[k]));
  const focus = (k) => {
    $$("#outcome .oc-slice").forEach((c) => c.classList.toggle("dim", k != null && +c.dataset.k !== k));
    $$("#outcome .oc-legend button").forEach((b) => b.classList.toggle("on", +b.dataset.k === k));
    setCenter(k);
  };
  $$("#outcome .oc-slice, #outcome .oc-legend button").forEach((el) => {
    el.addEventListener("pointerenter", () => focus(+el.dataset.k));
    el.addEventListener("pointerleave", () => focus(state.ocPick ?? null));
    el.addEventListener("click", () => { state.ocPick = +el.dataset.k; focus(state.ocPick); showOutcomeList(slices[state.ocPick], unit); });
    el.addEventListener("keydown", (e) => { if (e.key === "Enter") el.dispatchEvent(new Event("click")); });
  });
  state.ocPick = null;
  playOutcome();
}
function playOutcome() {   // draw the slices in, one after another
  const cs = $$("#outcome .oc-slice");
  if (!cs.length) return;
  const C = 2 * Math.PI * 110;
  cs.forEach((c) => (c.style.transition = "none", c.setAttribute("stroke-dasharray", `0 ${C.toFixed(1)}`)));
  void $("#outcome").offsetWidth;
  requestAnimationFrame(() => cs.forEach((c) => {
    c.style.transition = "";
    c.style.transitionDelay = `${c.dataset.delay}, 0s, 0s`;
    c.setAttribute("stroke-dasharray", `${c.dataset.len} ${C.toFixed(1)}`);
  }));
}
function showOutcomeList(s, unit) {
  const box = $("#oc-list"), avail = state.info.dataset_available, classes = state.tp.classes;
  const items = [...s.k ? (state.tp[state.level].filter((it) => outcomeOf(it, state.level === "case" ? (state.info.urgent_threshold_case ?? state.info.urgent_threshold) : state.info.urgent_threshold) === s.o.key)) : []]
    .sort((a, b) => (s.o.key === "miss" ? a.pu - b.pu : b.p[b.pred] - a.p[a.pred]));
  const shown = items.slice(0, 18);
  box.innerHTML = `<div class="oc-list-head"><h3><span class="oc-sw sm" style="--c:${s.o.color}">${s.o.icon}</span>${esc(s.o.label)}: ${int(items.length)} ${unit}s</h3>
      <span class="muted small">${items.length > shown.length ? `showing ${shown.length} · ` : ""}${avail ? "click one to analyse it" : "thumbnails appear when the dataset folder is on this computer"}</span></div>
    <div class="drill-grid">${shown.map((it, k) => `
      <button class="drill-item" data-k="${k}" ${avail ? "" : "disabled"}>
        ${avail ? `<img src="/api/scan?file=${encodeURIComponent(it.file)}&w=240" alt="Test scan ${esc(it.file)}" loading="lazy">` : `<div class="noimg">${esc(it.file.split("/").pop())}</div>`}
        <div class="d-body">true <b>${esc(classes[it.true])}</b> · predicted <b>${esc(classes[it.pred])}</b><br><span class="muted">P(urgent) ${pct(it.pu, 0)} · patient ${esc(it.patient)}</span></div>
      </button>`).join("") || `<p class="muted">None.</p>`}</div>`;
  if (avail) $$(".drill-item", box).forEach((b) => b.addEventListener("click", async () => {
    const it = shown[+b.dataset.k];
    const blob = await (await fetch(`/api/scan?file=${encodeURIComponent(it.file)}`)).blob();
    analyse(blob, it.file.split("/").pop(), classes[it.true]);
  }));
}

/* ======================= playful layer ======================= */
// 7. the mascot: a friendly eye. mood: "" | "looking" | "happy" | "worried"
function mascotSvg(mood = "", cls = "") {
  return `<svg class="mascot ${cls} ${mood}" viewBox="0 0 100 100" aria-hidden="true">
    <path class="brow" d="M18 20 L40 26 M82 20 L60 26"/>
    <g class="lash"><path d="M30 30 l-6 -9 M50 25 v-11 M70 30 l6 -9"/></g>
    <path class="white" d="M8 54 C24 26 76 26 92 54 C76 82 24 82 8 54z"/>
    <g class="iris"><circle cx="50" cy="54" r="17" fill="#c2406b"/><circle cx="50" cy="54" r="8.5" fill="#2b2124"/><circle cx="55" cy="48" r="4" fill="#fff"/></g>
    <path class="lid" d="M8 54 C24 26 76 26 92 54 C76 46 24 46 8 54z"/>
    <ellipse class="cheek" cx="16" cy="76" rx="8" ry="4.5"/><ellipse class="cheek" cx="84" cy="76" rx="8" ry="4.5"/>
    <path class="smile" d="M38 88 Q50 97 62 88"/>
  </svg>`;
}
// the pink highlight slides to the current page's link
function moveNavInk() {
  const ink = $(".nav-ink"), a = $(".nav a[aria-current]");
  if (!ink) return;
  if (!a) { ink.style.opacity = "0"; return; }
  ink.style.opacity = "1";
  ink.style.width = `${a.offsetWidth}px`;
  ink.style.transform = `translateX(${a.offsetLeft}px)`;
}
function initHeader() {
  const top = $(".top");
  const onScroll = () => {
    const was = top.classList.contains("scrolled");
    top.classList.toggle("scrolled", window.scrollY > 10);
    if (was !== top.classList.contains("scrolled")) moveNavInk();
  };
  $(".top-inner").addEventListener("transitionend", moveNavInk);   // the pill changes width: follow the links
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", moveNavInk);
  if (document.fonts) document.fonts.ready.then(moveNavInk);
  onScroll();
}

function initMascots() {
  $("#brand-eye").innerHTML = mascotSvg("", "sm");
  $("#hero-mascot").innerHTML = mascotSvg("", "lg");
  $("#empty-state").insertAdjacentHTML("afterbegin", mascotSvg());
  const iris = $("#hero-mascot .iris");
  if (!iris || reduceMotion) return;
  window.addEventListener("pointermove", (e) => {     // the hero eye follows the pointer
    if (state.page !== "home") return;
    const b = iris.ownerSVGElement.getBoundingClientRect();
    const dx = e.clientX - (b.left + b.width / 2), dy = e.clientY - (b.top + b.height / 2);
    const d = Math.hypot(dx, dy) || 1, k = Math.min(1, d / 300);
    iris.style.transform = `translate(${(dx / d) * 11 * k}px, ${(dy / d) * 6 * k}px)`;
  });
}

// 1. retina layers drifting behind the headline
function initWaves() {
  const svg = $("#waves");
  if (!svg) return;
  const lines = [
    { y: 150, a: 16, c: "#f3a9bd", o: 0.55, s: 70 }, { y: 185, a: 12, c: "#f7c3d1", o: 0.6, s: 95 },
    { y: 215, a: 10, c: "#ffd84d", o: 0.55, s: 60 }, { y: 245, a: 14, c: "#f3a9bd", o: 0.45, s: 110 },
    { y: 285, a: 18, c: "#e2809c", o: 0.5, s: 80 }, { y: 320, a: 9, c: "#ffe48a", o: 0.6, s: 130 },
  ];
  svg.innerHTML = lines.map((l, k) => {
    let d = "";
    for (let x = 0; x <= 2400; x += 20) {   // period 800 so a shift of 800 loops seamlessly
      const t = (x / 800) * 2 * Math.PI;
      const y = l.y + l.a * Math.sin(t + k) + l.a * 0.45 * Math.sin(2 * t + k * 1.7) - 26 * Math.exp(-(((x % 800) - 400) ** 2) / 9000);
      d += `${x ? "L" : "M"}${x},${y.toFixed(1)} `;
    }
    return `<path d="${d}" stroke="${l.c}" stroke-opacity="${l.o}" style="animation-duration:${l.s}s"/>`;
  }).join("");
}

// 9. a small drawn diagram of each condition on OCT
function condArt(c) {
  const ilmNormal = "M0,26 C60,26 78,26 88,34 C94,39 106,39 112,34 C122,26 140,26 200,26";
  const ilm = {
    NORMAL: ilmNormal, DRUSEN: ilmNormal,
    DME: "M0,24 C50,24 66,14 84,14 C96,14 104,18 116,14 C134,10 150,24 200,24",
    CNV: "M0,26 C60,26 74,20 88,18 C96,17 104,17 112,18 C126,20 140,26 200,26",
  }[c] || ilmNormal;
  const layers = [38, 46, 54].map((y) => `<path d="M0,${y} C70,${y} 80,${y + (c === "DME" ? -6 : c === "CNV" ? -5 : 2)} 100,${y + (c === "DME" ? -6 : c === "CNV" ? -5 : 2)} C120,${y + (c === "DME" ? -6 : c === "CNV" ? -5 : 2)} 130,${y} 200,${y}" stroke="var(--ink-3)" stroke-opacity=".45" stroke-width="1.4" fill="none"/>`).join("");
  let rpe = `<path d="M0,64 H200" stroke="var(--rose)" stroke-width="4" fill="none" stroke-linecap="round"/>`;
  let extra = "";
  if (c === "DRUSEN") {
    rpe = `<path d="M0,64 H38 Q48,50 58,64 H92 Q104,46 116,64 H146 Q154,54 162,64 H200" stroke="var(--rose)" stroke-width="4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`;
    extra = `<path d="M40,64 Q48,54 56,64z M94,64 Q104,50 114,64z M148,64 Q154,57 160,64z" fill="var(--s4)" opacity=".85"/>`;
  } else if (c === "DME") {
    extra = `<g fill="var(--s2)" fill-opacity=".3" stroke="var(--s2)" stroke-width="1.5"><ellipse cx="80" cy="36" rx="10" ry="7"/><ellipse cx="102" cy="40" rx="12" ry="9"/><ellipse cx="124" cy="34" rx="8" ry="6"/><ellipse cx="60" cy="42" rx="6" ry="4"/></g>`;
  } else if (c === "CNV") {
    rpe = `<path d="M0,64 H74 Q100,36 126,64 H200" stroke="var(--rose)" stroke-width="4" fill="none" stroke-linecap="round"/>`;
    extra = `<path d="M78,64 Q100,40 122,64z" fill="var(--s1)" fill-opacity=".3"/><path d="M84,66 q6,-10 12,-4 t10,-8 t10,6 M92,72 q8,-8 14,-2 t8,-6" stroke="#dc3c3d" stroke-width="1.6" fill="none" stroke-linecap="round"/>`;
  }
  return `<svg viewBox="0 0 200 90" preserveAspectRatio="none" role="img" aria-label="Diagram of ${esc(c)} on an OCT cross-section">
    <rect x="0" y="66" width="200" height="24" fill="var(--pink)" opacity=".35"/>
    <path d="${ilm} V0 H0z" fill="var(--surface)" opacity=".6"/>${layers}
    <path d="${ilm}" stroke="var(--ink)" stroke-width="2.2" fill="none"/>${extra}${rpe}</svg>`;
}

// 4. a gentle 3-D tilt under the pointer
function initTilt(root = document) {
  if (reduceMotion || !window.matchMedia("(hover: hover)").matches) return;
  $$(".tilt", root).forEach((el) => {
    if (el.dataset.tilt) return;
    el.dataset.tilt = "1";
    el.addEventListener("pointermove", (e) => {
      const b = el.getBoundingClientRect();
      const x = (e.clientX - b.left) / b.width - 0.5, y = (e.clientY - b.top) / b.height - 0.5;
      el.style.transform = `perspective(700px) rotateX(${(-y * 6).toFixed(2)}deg) rotateY(${(x * 8).toFixed(2)}deg) translateY(-4px)`;
    });
    el.addEventListener("pointerleave", () => (el.style.transform = ""));
  });
}

// 12. light / dark
function initTheme() {
  const btn = $("#theme-btn");
  const sync = () => btn.setAttribute("aria-label", document.documentElement.dataset.theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
  sync();
  btn.addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme !== "dark";
    if (dark) document.documentElement.dataset.theme = "dark"; else delete document.documentElement.dataset.theme;
    try { localStorage.setItem("retinascan_theme", dark ? "dark" : "light"); } catch (_) { /* private mode */ }
    sync();
  });
}

const STAT_ICON = {
  scans: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="5" width="18" height="14" rx="3"/><path d="M5 14c3-3 5 1 7-1s4-3 7 0"/></svg>',
  patients: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c.8-3.6 3.4-5.5 6.5-5.5s5.7 1.9 6.5 5.5"/><circle cx="17" cy="9" r="2.6"/><path d="M16 14.6c2.7.1 4.6 1.8 5.3 4.6"/></svg>',
  acc: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/></svg>',
  auc: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20V4M4 20h16"/><path d="M4 20c1-9 5-13 16-14"/></svg>',
  speed: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2L4 14h7l-1 8 9-12h-7z"/></svg>',
};

/* ======================= start ======================= */
(async function main() {
  initDisclaimer();
  initTheme();
  initHeader();
  initWaves();
  initMascots();
  window.addEventListener("hashchange", route);
  initUpload();
  initGallery();
  initReport();
  initSubtabs();
  initParallax();
  observeReveals();
  route();
  try {
    await loadModels();
  } catch (err) {
    const msg = `<div class="alert bad"><strong>The app could not start.</strong> ${esc(err.message)}</div>`;
    $("#result").innerHTML = msg;
    $("#home-stats").innerHTML = msg;
  }
})();
