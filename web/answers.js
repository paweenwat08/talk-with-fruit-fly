"use strict";

// Lab: "Train it to answer" (design 2026-11-21-train-to-answer). The person lists cue words with
// a right answer and 1-3 wrong ones; the server trains the fly's memory centre and tests it.
// Server text is inserted with textContent only.

(function () {
  const MAX_ROWS = 10;
  const POLL_MS = 1000;
  const EXAMPLE = LANG === "th"
    ? [["หิว", "กิน", "นอน, บิน"], ["ง่วง", "นอน", "กิน, บิน"], ["กลัว", "บิน", "กิน, นอน"]]
    : [["hungry", "eat", "sleep, fly"], ["sleepy", "sleep", "eat, fly"], ["scared", "fly", "eat, sleep"]];

  const rows = document.getElementById("answer-rows");
  const addBtn = document.getElementById("answer-add");
  const trainBtn = document.getElementById("answer-train");
  const status = document.getElementById("answer-status");
  const score = document.getElementById("answer-score");
  const memoryLine = document.getElementById("memory-answers");
  if (!rows) return;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function input(value, label) {
    const i = el("input", "word-input");
    i.type = "text";
    i.maxLength = 60;
    i.autocomplete = "off";
    i.spellcheck = false;
    i.value = value || "";
    i.setAttribute("aria-label", label);
    return i;
  }

  function updateAdd() {
    addBtn.disabled = rows.children.length >= MAX_ROWS;
  }

  function addRow(cue, right, wrong) {
    const n = rows.children.length + 1;
    const li = el("li", "answer-row");
    const remove = el("button", "icon-btn answer-remove", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", t("Remove question {n}", { n }));
    remove.addEventListener("click", () => { li.remove(); updateAdd(); });
    li.append(input(cue, t("Question {n}: cue word", { n })), input(right, t("Question {n}: right answer", { n })),
      input(wrong, t("Question {n}: wrong answers", { n })), remove, el("p", "answer-result small"));
    rows.append(li);
    updateAdd();
    return li;
  }

  function collect() {
    return [...rows.children].map((li) => {
      const [cue, right, wrong] = [...li.querySelectorAll("input")].map((i) => i.value.trim());
      return { li, cue, right, wrong: wrong.split(/[,،、\s]+/).map((w) => w.trim()).filter(Boolean) };
    }).filter((r) => r.cue || r.right || r.wrong.length);
  }

  function showResult(li, r) {
    const p = li.querySelector(".answer-result");
    const votes = (r.counts || {})[r.winner] || 0;
    p.textContent = (r.correct ? "✓ " : "✗ ") +
      t("{a} of {n} flies answered '{w}'", { a: votes, n: r.n, w: r.winner });
    p.className = "answer-result small " + (r.correct ? "answer-ok" : "answer-bad");
  }

  function showScore(s) {
    score.textContent = s ? t("{c} of {t} right", { c: s.correct, t: s.total }) : "";
    if (memoryLine) {
      memoryLine.hidden = !s;
      memoryLine.textContent = s ? t("Trained answers: {c} of {t} right", { c: s.correct, t: s.total }) : "";
    }
  }

  async function detail(r) {
    let d = null;
    try { d = (await r.json()).detail; } catch (e) { /* not JSON */ }
    if (typeof d === "string" && d) {
      // flybrain/answers.py parse_items messages, in the page language
      const q = /^Question (\d+): (.*)$/.exec(d);
      if (q) return t("Question {n}:", { n: q[1] }) + " " + t(q[2]);
      const twice = /^The cue '(.*)' is used twice$/.exec(d);
      if (twice) return t("The cue '{c}' is used twice", { c: twice[1] });
      return t(d);
    }
    if (Array.isArray(d) && d.length && d[0].msg) return String(d[0].msg).replace(/^Value error, /, "");
    return t("server error (HTTP {s})", { s: r.status });
  }

  async function train() {
    const items = collect();
    status.className = "run-status";
    for (const li of rows.children) li.querySelector(".answer-result").textContent = "";
    trainBtn.disabled = true;
    try {
      let r;
      try {
        r = await fetch("/api/lab/answers/train", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ items: items.map((x) => ({ cue: x.cue, answer: x.right, wrong: x.wrong })) }),
        });
      } catch (e) {
        throw new Error(t("Could not reach the server."));
      }
      if (!r.ok) throw new Error(await detail(r));
      const { job_id: jobId } = await r.json();
      status.textContent = t("Starting…");
      let job;
      for (;;) {
        await new Promise((res) => setTimeout(res, POLL_MS));
        const jr = await fetch("/api/lab/jobs/" + encodeURIComponent(jobId));
        if (!jr.ok) throw new Error(t("Lost contact with the server."));
        job = await jr.json();
        if (job.state === "done" || job.state === "failed") break;
        status.textContent = job.state === "queued"
          ? t("Waiting for the brain (another simulation is running)…")
          : t("Training trial {i} of {n}…", { i: Math.min(job.total, job.trials.length + 1), n: job.total });
      }
      if (job.state === "failed") {
        throw new Error(t("Training failed: {e}. The saved answers are unchanged.", { e: job.error || t("unknown error") }));
      }
      status.textContent = t("Done. Ask in Chat with a message that contains a cue word.");
      job.result.items.forEach((res, k) => { if (items[k]) showResult(items[k].li, res); });
      showScore(job.result.score);
    } catch (e) {
      status.className = "run-status form-error";
      status.textContent = e.message;
    } finally {
      trainBtn.disabled = false;
    }
  }

  async function load() {
    let data = null;
    try {
      const r = await fetch("/api/lab/answers");
      if (r.ok) data = await r.json();
    } catch (e) { /* the example rows still work */ }
    if (data && data.items && data.items.length) {
      for (const res of data.items) showResult(addRow(res.cue, res.answer, res.wrong.join(", ")), res);
      showScore(data.score);
    } else {
      for (const [c, a, w] of EXAMPLE) addRow(c, a, w);
      showScore(null);
    }
    if (data && data.warning) {
      status.className = "run-status form-error";
      status.textContent = data.warning;
    }
  }

  addBtn.addEventListener("click", () => {
    const li = addRow("", "", "");
    li.querySelector("input").focus();
  });
  trainBtn.addEventListener("click", train);
  // after "Reset fly" the memory panel reloads: refresh the answers line too
  window.refreshAnswerSummary = async function () {
    try {
      const r = await fetch("/api/lab/answers");
      if (!r.ok) return;
      const score = (await r.json()).score;
      showScore(score);
      if (!score) {  // nothing saved any more (e.g. "Reset fly"): old ✓/✗ lines would mislead
        for (const p of rows.querySelectorAll(".answer-result")) {
          p.textContent = "";
          p.className = "answer-result small";
        }
      }
    } catch (e) { /* keep the old line */ }
  };
  // after loading the starter fly: show its trained questions instead of what was typed
  window.reloadAnswers = function () {
    rows.replaceChildren();
    load();
  };
  load();
})();
