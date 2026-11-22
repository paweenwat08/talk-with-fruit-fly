"use strict";

// Fly lab: word-learning experiments (spec §9, layout B: three steps + animated T-maze).
// All server-provided text is inserted with textContent, never innerHTML.
// The rate model has no natural mode (spec §16), so every run is optogenetic.

const MAX_WORD = 30;
const POLL_MS = 1000;
const POLL_RETRIES = 3; // transient poll failures tolerated before giving up
const ODOR_DEBOUNCE_MS = 300;
const SVG_NS = "http://www.w3.org/2000/svg";
const SPELLING_TIP = t("The fly smells each word as a fixed odor; spelling means nothing to it.");
const EXPECTED_TIP = t("the average over the flies' choice probabilities");

const PRESETS = [
  { id: "naive", label: "Naive control",
    text: "Untrained flies split about evenly between two new odors (PI ≈ 0)." },
  { id: "appetitive", label: "Appetitive",
    text: "Flies that smell an odor while their reward dopamine neurons fire later walk toward it (PI > 0)." },
  { id: "aversive", label: "Aversive",
    text: "Flies that smell an odor while their punishment dopamine neurons fire later avoid it (PI < 0)." },
  { id: "extinction", label: "Extinction",
    text: "After aversive training, smelling the odor alone again weakens the avoidance." },
  { id: "custom", label: "Custom",
    text: "Choose the teaching signal, the number of pairings and extinction trials; CS− is optional." },
];
const PRESET_SIGNAL = { appetitive: "reward", aversive: "punishment", extinction: "punishment" };

const $ = (id) => document.getElementById(id);
const presetList = $("preset-list");
const csPlus = $("cs-plus");
const csMinus = $("cs-minus");
const overlapWarning = $("overlap-warning");
const wordsError = $("words-error");
const runBtn = $("run");
const runStatus = $("run-status");
const trialsWrap = $("trials-wrap");
const trialsList = $("trials");
const resultBox = $("result");
const tmaze = $("tmaze");
const resetBtn = $("reset");
const starterBtn = $("starter");
const resetStatus = $("reset-status");

let busy = false; // one lab request (run or reset) in flight at a time
const odor = { "cs-plus": null, "cs-minus": null }; // {word, glomeruli} | null per input

// ---------- small helpers ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

// a warning line: alert icon (replaces the old ⚠ emoji) + text
function withAlert(node, text) {
  node.replaceChildren(icon("alert"), document.createTextNode(text));
  return node;
}

function svgEl(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
  return node;
}

function fmtSigned(x) {
  const n = Number(x) || 0;
  return (n < 0 ? "−" : "+") + Math.abs(n).toFixed(2);
}

function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Client-side copy of the server's word rule: lower-case, NFC, strip surrounding
// spaces and punctuation, 1-30 characters. Returns null when invalid.
function normalizeWord(s) {
  const w = String(s).normalize("NFC").toLowerCase().normalize("NFC")
    .replace(/^[\s\p{P}\p{Z}]+|[\s\p{P}\p{Z}]+$/gu, "");
  const n = [...w].length;
  return n >= 1 && n <= MAX_WORD ? w : null;
}

// Error text from a failed response: FastAPI `detail` may be a string or a pydantic list.
async function errorText(r) {
  let detail = null;
  try { detail = (await r.json()).detail; } catch (e) { /* not JSON */ }
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map((d) => (d && typeof d.msg === "string" ? d.msg : typeof d === "string" ? d : JSON.stringify(d))
      .replace(/^Value error, /, "")).join("; ");
  }
  return t("server error (HTTP {s})", { s: r.status });
}

// ---------- step ① ----------

function currentPreset() {
  const checked = document.querySelector('input[name="preset"]:checked');
  return checked ? checked.value : "appetitive";
}

function currentFly() {
  return document.querySelector('input[name="fly"]:checked').value;
}

function renderPresets() {
  for (const p of PRESETS) {
    const label = el("label", "preset-card");
    const input = el("input");
    input.type = "radio";
    input.name = "preset";
    input.value = p.id;
    if (p.id === "appetitive") input.checked = true;
    input.addEventListener("change", updatePresetOptions);
    const body = el("span", "preset-body");
    body.append(el("strong", null, t(p.label)), el("span", "preset-text", t(p.text)));
    label.append(input, body);
    presetList.append(label);
  }
}

function updatePresetOptions() {
  const preset = currentPreset();
  const custom = preset === "custom";
  $("custom-options").hidden = preset === "naive";
  $("signal-field").hidden = !custom;
  $("pairings-field").hidden = preset === "naive";
  $("extinction-field").hidden = !(preset === "extinction" || custom);
  $("extinction").min = custom ? "0" : "1";
  $("cs-plus-role").textContent = t(preset === "naive" ? "(tested only)" : "(paired with the teaching signal)");
  $("cs-minus-role").textContent = t(custom ? "(optional; blank tests against air)"
    : preset === "naive" ? "(tested only)" : "(presented alone)");
  wordsError.textContent = "";
}

// ---------- step ② ----------

function renderOdor(id) {
  const box = $(id + "-odor");
  box.replaceChildren();
  const o = odor[id];
  if (o === "invalid") {
    box.append(el("span", "form-error", t("Not a valid word (1–30 characters, not only punctuation).")));
  } else if (o === "error") {
    box.append(el("span", "form-error", t("Could not look up this word's odor.")));
  } else if (o && o.glomeruli) {
    box.append(el("span", "odor-label", t("Odor: glomeruli")));
    const list = el("ul", "chip-list");
    const other = odor[id === "cs-plus" ? "cs-minus" : "cs-plus"];
    const otherSet = new Set(other && other.glomeruli ? other.glomeruli : []);
    for (const g of o.glomeruli) {
      const li = el("li", "chip chip-static" + (otherSet.has(g) ? " chip-overlap" : ""), g);
      li.title = SPELLING_TIP;
      list.append(li);
    }
    box.append(list);
  }
}

function updateOverlap() {
  const a = odor["cs-plus"];
  const b = odor["cs-minus"];
  renderOdor("cs-plus");
  renderOdor("cs-minus");
  const shared = a && b && a.glomeruli && b.glomeruli ? a.glomeruli.filter((g) => b.glomeruli.includes(g)) : [];
  if (a && b && a.word && a.word === b.word) {
    overlapWarning.textContent = t("CS+ and CS− are the same word; pick two different words.");
    overlapWarning.hidden = false;
  } else if (shared.length) {
    withAlert(overlapWarning, t("The two words share {g} {list}, so they smell partly alike to the fly and are harder to tell apart.",
      { g: shared.length === 1 ? "glomerulus" : "glomeruli", list: shared.join(", ") }));
    overlapWarning.hidden = false;
  } else {
    overlapWarning.textContent = "";
    overlapWarning.hidden = true;
  }
}

const odorTimers = {};
const odorSeq = { "cs-plus": 0, "cs-minus": 0 };

async function lookupOdor(input) {
  const id = input.id;
  const seq = ++odorSeq[id];
  const raw = input.value;
  if (!raw.trim()) {
    odor[id] = null;
    updateOverlap();
    return;
  }
  if (normalizeWord(raw) === null) {
    odor[id] = "invalid";
    updateOverlap();
    return;
  }
  let value;
  try {
    const r = await fetch("/api/lab/odor?word=" + encodeURIComponent(raw));
    if (r.status === 422) value = "invalid";
    else if (!r.ok) value = "error";
    else value = await r.json();
  } catch (e) {
    value = "error";
  }
  if (seq !== odorSeq[id]) return; // a newer lookup for this input is on its way
  odor[id] = value;
  updateOverlap();
}

function scheduleOdor(input) {
  clearTimeout(odorTimers[input.id]);
  odorTimers[input.id] = setTimeout(() => lookupOdor(input), ODOR_DEBOUNCE_MS);
}

// The request body for the current form, or an error string.
function buildRequest() {
  const preset = currentPreset();
  const plus = normalizeWord(csPlus.value);
  if (plus === null) return t("Type a valid CS+ word (1–30 characters).");
  let minus = null;
  if (csMinus.value.trim()) {
    minus = normalizeWord(csMinus.value);
    if (minus === null) return t("Type a valid CS− word (1–30 characters), or leave it blank.");
  } else if (preset !== "custom") {
    return t("This experiment compares two words: type a CS− word.");
  }
  if (minus !== null && minus === plus) return t("Pick two different words.");
  const body = { preset, cs_plus: plus, fly: currentFly() };
  if (minus !== null) body.cs_minus = minus;
  if (preset === "custom") {
    body.signal = document.querySelector('input[name="signal"]:checked').value;
  }
  const counts = [];
  if (preset !== "naive") counts.push(["pairings", 1]);
  if (preset === "extinction") counts.push(["extinction", 1]);
  if (preset === "custom") counts.push(["extinction", 0]);
  for (const [name, lo] of counts) {
    const v = Number($(name).value);
    if (!Number.isInteger(v) || v < lo || v > 12) {
      return t("{f} must be a whole number from {lo} to 12.", { f: t(name === "pairings" ? "Pairings" : "Extinction trials"), lo });
    }
    body[name] = v;
  }
  return body;
}

function describe(body) {
  const preset = PRESETS.find((p) => p.id === body.preset);
  const signal = body.signal || PRESET_SIGNAL[body.preset];
  const parts = [preset ? t(preset.label) : body.preset,
    "'" + body.cs_plus + "' (CS+) vs " + (body.cs_minus ? "'" + body.cs_minus + "' (CS−)" : t("air"))];
  if (body.pairings) {
    parts.push(t(signal === "punishment" ? "{n} pairings with punishment" : "{n} pairings with reward", { n: body.pairings }));
  }
  if (body.extinction !== undefined && body.preset !== "appetitive" && body.preset !== "aversive") {
    parts.push(t("{n} extinction trials", { n: body.extinction }));
  }
  parts.push(t(body.fly === "memory" ? "this fly's memory" : "fresh fly"));
  return parts.join(" · ");
}

// ---------- steps ----------

function showStep(n, focus = true) {
  if (n === 3) {
    const body = buildRequest();
    if (typeof body === "string") {
      wordsError.textContent = body;
      n = 2;
    } else {
      wordsError.textContent = "";
      $("run-summary").textContent = describe(body);
    }
  }
  for (const k of [1, 2, 3]) $("step-" + k).hidden = k !== n;
  for (const tab of document.querySelectorAll(".step-tab")) {
    if (Number(tab.dataset.step) === n) tab.setAttribute("aria-current", "step");
    else tab.removeAttribute("aria-current");
  }
  if (focus) {
    const heading = $("step-" + n + "-title");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
}

// ---------- step ③: trials ----------

function expectedTrials(body) {
  const n = body.preset === "naive" ? 0 : body.pairings || 0;
  const m = body.preset === "extinction" || body.preset === "custom" ? body.extinction || 0 : 0;
  return n * (body.cs_minus ? 2 : 1) + m + (body.cs_minus ? 3 : 2);
}

function trialItem(tr) {
  const li = el("li", "trial trial-" + tr.kind);
  li.append(el("span", "trial-i", (Number(tr.i) || 0) + 1));
  let text;
  if (tr.kind === "pair") {
    // the signal is an icon: lightning for punishment, sweet for reward
    const span = el("span", "trial-text", tr.word + " + ");
    span.append(icon(tr.signal === "punishment" ? "zap" : "candy", t(tr.signal === "punishment" ? "punishment" : "reward")));
    li.append(span);
  } else if (tr.kind === "extinction") text = t("{w} alone", { w: tr.word });
  else if (tr.kind === "test") text = t("test {w}", { w: tr.word == null ? t("air") : tr.word });
  else text = tr.word;
  if (tr.kind !== "pair") li.append(el("span", "trial-text", text));
  li.title = tr.kind === "pair" ? t("CS+ with {s}", { s: t(tr.signal || "teaching signal") })
    : t(tr.kind === "cs_minus" ? "CS− alone" : tr.kind === "extinction" ? "extinction: CS+ alone" : "T-maze arm");
  if (tr.flag) {
    const flag = el("span", "trial-flag");
    flag.append(icon("alert"));
    const why = tr.flag === "weak_dopamine" ? t("weak dopamine: this pairing taught little") : String(tr.flag);
    flag.title = why;
    flag.setAttribute("aria-label", why);
    li.append(flag);
    li.classList.add("trial-flagged");
  }
  return li;
}

function renderTrials(trials) {
  // trials only ever grow: append the new ones
  for (let k = trialsList.children.length; k < trials.length; k++) trialsList.append(trialItem(trials[k]));
  trialsWrap.hidden = trials.length === 0;
}

// ---------- step ③: T-maze ----------

const ARM = { left: { x0: 16, x1: 130 }, right: { x0: 190, x1: 304 }, y0: 30, y1: 66 };
const STEM = { x0: 140, x1: 180, y0: 78, y1: 156 };
const JUNCTION = { x: 160, y: 48 };

function armSlot(side, k, n) {
  const rows = 5;
  const cols = Math.max(20, Math.ceil(n / rows));
  const w = ARM.left.x1 - ARM.left.x0;
  const dx = w / cols;
  const dy = (ARM.y1 - ARM.y0) / rows;
  const col = Math.floor(k / rows);
  const row = k % rows;
  // fill from the far end of the arm toward the junction
  const x = side === "left" ? ARM.left.x0 + dx / 2 + col * dx : ARM.right.x1 - dx / 2 - col * dx;
  return { x, y: ARM.y0 + dy / 2 + row * dy };
}

function stemSlot(i, n) {
  const cols = 10;
  const rows = Math.max(1, Math.ceil(n / cols));
  const dx = (STEM.x1 - STEM.x0) / cols;
  const dy = (STEM.y1 - STEM.y0) / rows;
  return { x: STEM.x0 + dx / 2 + (i % cols) * dx, y: STEM.y0 + dy / 2 + Math.floor(i / cols) * dy };
}

// Draws the maze with A (CS+) on the right arm; returns the dots' running animations.
function drawTmaze(result) {
  const aName = result.a;
  const bName = result.b == null ? t("air") : result.b;
  const choices = Array.isArray(result.choices) ? result.choices : [];
  const n = (Number(result.n_a) || 0) + (Number(result.n_b) || 0) || choices.length;
  tmaze.replaceChildren();
  tmaze.append(svgEl("path", {
    class: "maze", d: "M10 24 H310 V72 H184 V162 H136 V72 H10 Z",
  }));
  const left = svgEl("text", { class: "arm-label", x: 12, y: 16 });
  left.textContent = bName + " · " + (Number(result.n_b) || 0);
  const right = svgEl("text", { class: "arm-label", x: 308, y: 16, "text-anchor": "end" });
  right.textContent = (Number(result.n_a) || 0) + " · " + aName;
  tmaze.append(left, right);
  tmaze.setAttribute("aria-label", "T-maze: " + (Number(result.n_a) || 0) + " of " + n + " flies went to '" +
    aName + "' (right arm), " + (Number(result.n_b) || 0) + " to " + (result.b == null ? "air" : "'" + bName + "'") +
    " (left arm)");

  const animate = !reducedMotion() && typeof Element.prototype.animate === "function";
  const counts = { a: 0, b: 0 };
  const anims = [];
  const stagger = Math.min(20, 1500 / Math.max(1, n));
  const duration = 900;
  for (let i = 0; i < n; i++) {
    const choice = choices[i] === "b" ? "b" : "a";
    const side = choice === "a" ? "right" : "left";
    const end = armSlot(side, counts[choice]++, n);
    const dot = svgEl("circle", { class: "fly-dot fly-dot-" + choice, cx: end.x.toFixed(2), cy: end.y.toFixed(2), r: 2.1 });
    tmaze.append(dot);
    if (animate) {
      const start = stemSlot(i, n);
      anims.push(dot.animate([
        { transform: "translate(" + (start.x - end.x) + "px," + (start.y - end.y) + "px)" },
        { transform: "translate(" + (JUNCTION.x - end.x) + "px," + (JUNCTION.y - end.y) + "px)", offset: 0.5 },
        { transform: "translate(0px,0px)" },
      ], { duration, delay: i * stagger, easing: "ease-in-out", fill: "backwards" }));
    }
  }
  return anims;
}

// the server's one-line reading of the result, rebuilt here so it follows the page language
// (same rule as flybrain/protocol.py _interpretation)
function interpretation(result) {
  if (LANG !== "th") return result.interpretation || "";
  const pi = Number(result.pi) || 0;
  const vars = { a: result.a, o: result.b == null ? t("air") : "'" + result.b + "'", pi: (pi < 0 ? "-" : "+") + Math.abs(pi).toFixed(2) };
  if (Math.abs(pi) <= (Number(result.se) || 0)) return t("Flies showed no clear preference between '{a}' and {o} (PI {pi})", vars);
  return t(pi > 0 ? "Flies approached '{a}' over {o} (PI {pi})" : "Flies avoided '{a}' over {o} (PI {pi})", vars);
}

let resultSeq = 0; // bumps on every run, so a late fill from an earlier run is dropped

function renderResult(job, body) {
  const seq = ++resultSeq;
  const result = job.result;
  resultBox.hidden = false;
  for (const id of ["result-headline", "result-expected", "result-interpretation", "result-air"]) $(id).textContent = "";
  $("result-saved").replaceChildren();
  const anims = drawTmaze(result);

  const n = (Number(result.n_a) || 0) + (Number(result.n_b) || 0);
  const fill = () => {
    $("result-headline").textContent = t("{a} of {n} flies chose '{w}' · PI {pi} ± {se}",
      { a: Number(result.n_a) || 0, n, w: result.a, pi: fmtSigned(result.pi), se: (Number(result.se) || 0).toFixed(2) });
    const exp = $("result-expected");
    exp.replaceChildren();
    const term = el("abbr", null, t("expected PI"));
    term.title = EXPECTED_TIP;
    exp.append(term, document.createTextNode(" " + fmtSigned(result.expected_pi)));
    $("result-interpretation").textContent = interpretation(result);
    if (result.b != null && result.pi_vs_air != null) {
      $("result-air").textContent = t("'{w}' vs air: PI {pi} (expected {e})",
        { w: result.a, pi: fmtSigned(result.pi_vs_air), e: fmtSigned(result.expected_pi_vs_air) });
    }
    const flags = Array.isArray(result.flags) ? result.flags : [];
    const flagBox = $("result-flags");
    flagBox.hidden = flags.length === 0;
    if (flags.length) {
      withAlert(flagBox, t("Weak teaching signal on trial {t}: those pairings taught little.",
        { t: flags.map((i) => (Number(i) || 0) + 1).join(", ") }));
    } else {
      flagBox.textContent = "";
    }
    const saved = $("result-saved");
    if (job.vault_note) {
      const name = String(job.vault_note).split(/[\\/]/).pop();
      const li = el("li", null, t("Saved to vault: {n}", { n: name }));
      li.title = String(job.vault_note);
      saved.append(li);
      const taught = result.params ? Number(result.params.n) > 0 : body.preset !== "naive";
      saved.append(el("li", null, taught ? t("Memory updated: '{w}'", { w: result.a }) : t("Memory unchanged (no training)")));
    } else if (body.fly === "fresh") {
      saved.append(el("li", null, t("Fresh fly: nothing saved to the vault.")));
    }
  };
  // the PI follows the dots; the timeout covers a paused animation clock (background tab)
  const settled = Promise.allSettled(anims.map((x) => x.finished));
  const settleMs = anims.length ? anims.length * 20 + 2500 : 0;
  Promise.race([settled, sleep(settleMs)]).then(() => { if (seq === resultSeq) fill(); });
}

// ---------- step ③: running ----------

function setBusy(on) {
  busy = on;
  runBtn.disabled = on;
  resetBtn.disabled = on;
  starterBtn.disabled = on;
  $("import").disabled = on;
}

async function runExperiment() {
  if (busy) {
    runStatus.textContent = t("An experiment is already running.");
    return;
  }
  const body = buildRequest();
  if (typeof body === "string") {
    runStatus.textContent = body;
    return;
  }
  setBusy(true);
  try {
    resultSeq++;
    trialsList.replaceChildren();
    trialsWrap.hidden = true;
    resultBox.hidden = true;
    runStatus.className = "run-status";
    runStatus.textContent = t("Starting…");
    let r;
    try {
      r = await fetch("/api/lab/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (e) {
      fail(t("Could not reach the server."));
      return;
    }
    if (!r.ok) {
      fail(t("The server rejected the experiment: {e}", { e: await errorText(r) }));
      return;
    }
    const { job_id: jobId } = await r.json();
    const total = expectedTrials(body);
    let job;
    let misses = 0; // consecutive transient poll failures
    for (;;) {
      let jr = null;
      try {
        jr = await fetch("/api/lab/jobs/" + encodeURIComponent(jobId));
        if (jr.status === 404) {
          fail(t("The server lost this experiment (was it restarted?). Memory is unchanged."));
          return;
        }
        if (!jr.ok) throw new Error(await errorText(jr));
        job = await jr.json();
        misses = 0;
      } catch (e) {
        if (++misses <= POLL_RETRIES) {
          await sleep(POLL_MS);
          continue;
        }
        fail((jr ? t("Could not read the experiment: {e}", { e: e.message }) : t("Lost contact with the server.")) +
          t(" The run may still complete — check the memory panel."));
        return;
      }
      renderTrials(job.trials || []);
      if (job.state === "done" || job.state === "failed") break;
      if (job.state !== "queued" && job.state !== "running") {
        fail(t("Unexpected job state: {s}", { s: String(job.state) }));
        return;
      }
      runStatus.textContent = job.state === "queued"
        ? t("Waiting for the brain (another simulation is running)…")
        : t("Running trial {i} of {n}…", { i: Math.min(total, (job.trials || []).length + 1), n: total });
      await sleep(POLL_MS);
    }
    if (job.state === "failed") {
      fail(t("The experiment failed: {e}. Memory is unchanged.", { e: job.error || t("unknown error") }));
      return;
    }
    runStatus.textContent = t("Done: {n} trials.", { n: (job.trials || []).length });
    renderResult(job, body);
    if (body.fly === "memory") loadMemory();
  } finally {
    setBusy(false);
  }
}

function fail(message) {
  runStatus.className = "run-status form-error";
  runStatus.textContent = message;
}

// ---------- memory panel ----------

async function loadMemory() {
  if (typeof window.refreshAnswerSummary === "function") window.refreshAnswerSummary();  // answers.js
  const list = $("memory-list");
  const warnings = $("memory-warnings");
  let data;
  try {
    const r = await fetch("/api/lab/memory");
    if (!r.ok) throw new Error(await errorText(r));
    data = await r.json();
  } catch (e) {
    list.replaceChildren(el("li", "form-error", t("Could not load the fly's memory.")));
    return;
  }
  list.replaceChildren();
  const words = data.words || [];
  if (!words.length) list.append(el("li", "small", t("No words learned yet.")));
  for (const w of words) {
    const li = el("li", "memory-word");
    const head = el("div", "memory-head");
    head.append(el("strong", null, w.word), el("span", "tag tag-" + w.valence, t(w.valence)));
    li.append(head);
    li.append(el("div", "mono small",
      t("PI vs air {pi} · scale {s}", { pi: fmtSigned(w.pi_vs_air), s: (Number(w.memory_scale) || 0).toFixed(2) })));
    if (w.glomeruli && w.glomeruli.length) li.append(el("div", "mono small", w.glomeruli.join(" · ")));
    list.append(li);
  }
  warnings.replaceChildren();
  for (const w of data.warnings || []) warnings.append(withAlert(el("li", "warning"), w));
  starterBtn.hidden = !data.starter_available;
}

async function resetFly() {
  if (busy) return;
  if (!window.confirm(t("Reset the fly? Its learned words move to the vault's Archive folder and it starts with an empty memory."))) return;
  setBusy(true);
  try {
    resetStatus.textContent = t("Resetting…");
    resetStatus.title = "";
    try {
      const r = await fetch("/api/lab/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      if (!r.ok) {
        resetStatus.textContent = t("Reset failed: {e}", { e: await errorText(r) });
        return;
      }
      const out = await r.json();
      const archive = String(out.archive || "");
      resetStatus.textContent = t("Archived to {p}", { p: archive.split(/[\\/]/).filter(Boolean).pop() || archive });
      resetStatus.title = archive;
    } catch (e) {
      resetStatus.textContent = t("Could not reach the server.");
      return;
    }
    await loadMemory();
  } finally {
    setBusy(false);
  }
}

// ---------- wiring ----------

for (const tab of document.querySelectorAll(".step-tab")) {
  tab.addEventListener("click", () => showStep(Number(tab.dataset.step)));
}
for (const btn of document.querySelectorAll("[data-goto]")) {
  btn.addEventListener("click", () => showStep(Number(btn.dataset.goto)));
}
for (const input of [csPlus, csMinus]) {
  input.addEventListener("input", () => {
    wordsError.textContent = "";
    scheduleOdor(input);
  });
}
runBtn.addEventListener("click", runExperiment);
resetBtn.addEventListener("click", resetFly);
starterBtn.addEventListener("click", startFromStarter);

// archive this fly's memory, then load the starter fly (starter/, built by scripts/build_starter_fly.py)
async function startFromStarter() {
  if (busy) return;
  if (!window.confirm(t("Start from the starter fly? This fly's memory moves to the vault's Archive folder first, then the starter fly's words and answers are loaded."))) return;
  setBusy(true);
  try {
    resetStatus.textContent = t("Loading the starter fly…");
    resetStatus.title = "";
    const r = await fetch("/api/lab/starter", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (!r.ok) {
      resetStatus.textContent = t(await errorText(r));
      return;
    }
    const out = await r.json();
    resetStatus.textContent = t("The starter fly is loaded. Old memory archived.");
    resetStatus.title = String(out.archive || "");
    await loadMemory();
    if (typeof window.reloadAnswers === "function") window.reloadAnswers();
  } catch (e) {
    resetStatus.textContent = t("Could not reach the server.");
  } finally {
    setBusy(false);
  }
}

// import: a .zip made by Export (flybrain/memory_zip.py); this fly's memory is archived first
const importBtn = $("import");
const importFile = $("import-file");
importBtn.addEventListener("click", () => { if (!busy) importFile.click(); });
importFile.addEventListener("change", async () => {
  const file = importFile.files[0];
  importFile.value = "";
  if (!file || busy) return;
  if (!window.confirm(t("Load the memory in {f}? This fly's memory moves to the vault's Archive folder first.", { f: file.name }))) return;
  setBusy(true);
  try {
    resetStatus.textContent = t("Loading the memory…");
    resetStatus.title = "";
    const bytes = new Uint8Array(await file.arrayBuffer());
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    const r = await fetch("/api/lab/import", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ zip: btoa(bin) }) });
    if (!r.ok) {
      resetStatus.textContent = t(await errorText(r));
      return;
    }
    const out = await r.json();
    resetStatus.textContent = t("Memory loaded. Old memory archived.");
    resetStatus.title = String(out.archive || "");
    await loadMemory();
    if (typeof window.reloadAnswers === "function") window.reloadAnswers();
  } catch (e) {
    resetStatus.textContent = t("Could not reach the server.");
  } finally {
    setBusy(false);
  }
});

renderPresets();
updatePresetOptions();
showStep(1, false);
lookupOdor(csPlus);
lookupOdor(csMinus);
loadMemory();

// phones: the Lab splits into three tabs (experiment / train answers / memory) so each is short;
// the long guide starts folded. Wider screens show everything and ignore the tabs.
if (window.matchMedia("(max-width: 600px)").matches) document.getElementById("lab-guide")?.removeAttribute("open");
document.body.dataset.labView = "run";
for (const b of document.querySelectorAll(".lab-views [data-view]")) {
  b.addEventListener("click", () => {
    document.body.dataset.labView = b.dataset.view;
    for (const o of document.querySelectorAll(".lab-views [data-view]")) o.setAttribute("aria-pressed", String(o === b));
    window.scrollTo({ top: document.querySelector(".lab-views").offsetTop - 8 });
  });
}
