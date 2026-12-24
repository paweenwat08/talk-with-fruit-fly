"use strict";

// Talk with a fruit fly: chat page (layout C).
// All server-provided text is inserted with textContent, never innerHTML.

const MAX_LEN = 500;
const REGION_TARGETS = {
  proboscis: ["proboscis"],
  antennae: ["antennae", "front-legs"],
  wings: ["wings", "legs"],
  legs: ["legs"],
};
const ALL_TARGETS = ["proboscis", "antennae", "front-legs", "wings", "legs"];

const thread = document.getElementById("thread");
const form = document.getElementById("talk-form");
const textarea = document.getElementById("message");
const counter = document.getElementById("counter");
const formError = document.getElementById("form-error");
const chipsBox = document.getElementById("channel-chips");
const flyTemplate = document.getElementById("fly");

let channels = []; // [{id, label, emoji, example, note, chip_intensity}]
let busy = false; // one request in flight at a time

// ---------- small DOM helpers ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function channelById(id) {
  return channels.find((c) => c.id === id);
}

// the sense's SVG icon (icons.js); a channel without one keeps its emoji. Decorative either way.
function senseMark(id, ch) {
  const svg = channelIcon(id);
  if (svg) return svg;
  if (!ch || !ch.emoji) return null;
  const em = el("span", "emoji", ch.emoji);
  em.setAttribute("aria-hidden", "true");
  return em;
}

function fmtHz(x) {
  const n = Number(x) || 0;
  return Math.abs(n) < 10 ? n.toFixed(1).replace(/\.0$/, "") : String(Math.round(n));
}

function fmtDelta(x) {
  const n = Number(x) || 0;
  return (n > 0 ? "+" : n < 0 ? "−" : "") + fmtHz(Math.abs(n));
}

function scrollToEnd() {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // The composer is sticky at the bottom, so scroll the page to its end: the
  // newest card then sits just above the composer instead of under it.
  window.scrollTo({ top: document.documentElement.scrollHeight, behavior: reduce ? "auto" : "smooth" });
}

// ---------- fly illustration ----------

function makeFly() {
  const svg = flyTemplate.content.firstElementChild.cloneNode(true);
  // ids must stay unique in the document: move them to data-part on the clone
  for (const id of ALL_TARGETS) {
    const g = svg.querySelector("#" + CSS.escape(id));
    g.removeAttribute("id");
    g.dataset.part = id;
    g.classList.add("region-none");
  }
  return svg;
}

// the fly on its grid "specimen" panel; live: "Simulated" or "Simulating…"
function specimen(fly, live) {
  const panel = el("div", "specimen");
  const bar = el("div", "spec-bar");
  bar.setAttribute("aria-hidden", "true");
  bar.append(el("span", null, t("Specimen · D. melanogaster")), el("span", "spec-live", t(live)));
  const scale = el("span", "spec-scale");
  scale.setAttribute("aria-hidden", "true");
  scale.append(el("i"), document.createTextNode("0.5 mm"));
  panel.append(bar, fly, scale);
  return panel;
}

function part(svg, name) {
  return svg.querySelector('[data-part="' + name + '"]');
}

function applyBehaviors(svg, behaviors) {
  const lit = [];
  for (const b of behaviors) {
    const targets = REGION_TARGETS[b.region] || [];
    for (const name of targets) {
      const g = part(svg, name);
      if (!g) continue;
      // two behaviors can share a part (escape and backing both light the legs): "none" never
      // turns off a part another behavior lit, and the stronger glow wins
      if (b.state === "none" && !g.classList.contains("region-none")) continue;
      if (b.state === "up" && g.classList.contains("region-up") &&
          Number(g.style.getPropertyValue("--glow")) >= (Number(b.glow) || 0)) continue;
      g.classList.remove("region-up", "region-suppressed", "region-none");
      g.dataset.behavior = b.id;
      if (b.state === "up") {
        g.classList.add("region-up");
        g.style.setProperty("--glow", String(Math.max(0, Math.min(1, Number(b.glow) || 0))));
      } else if (b.state === "suppressed") {
        g.classList.add("region-suppressed");
      } else {
        g.classList.add("region-none");
      }
    }
    if (b.state !== "none") lit.push(b.label + " " + (b.state === "up" ? "active" : "suppressed"));
  }
  // whole-body moves: escape hops, bitter-held-back feeding flinches (style.css)
  svg.classList.toggle("fly-escape", behaviors.some((b) => b.region === "wings" && b.state === "up"));
  svg.classList.toggle("fly-flinch", behaviors.some((b) => b.region === "proboscis" && b.state === "suppressed"));
  svg.setAttribute("aria-label",
    "Fly illustration: " + (lit.length ? lit.join(", ") : "no body part lit"));
}

// ---------- cards ----------

function addUserBubble(text, kind, iconNode) {
  document.body.classList.add("chatting");  // small screens fold the header away once you talk
  const row = el("div", "msg msg-user");
  const bubble = el("div", "bubble" + (kind === "stim" ? " bubble-stim" : ""), text);
  if (iconNode) bubble.prepend(iconNode, document.createTextNode(" "));
  row.append(bubble);
  thread.append(row);
}

function newCard() {
  const card = el("article", "card");
  const row = el("div", "msg msg-fly");
  row.append(card);
  thread.append(row);
  return card;
}

// text: "translating…" for typed messages (translation + simulation), "simulating…" for chips.
function showThinking(card, text) {
  card.replaceChildren();
  card.className = "card card-thinking";
  card.setAttribute("aria-busy", "true");
  const fly = makeFly();
  fly.setAttribute("aria-label", "Fly illustration: waiting for the simulation");
  card.append(specimen(fly, "Simulating…"));
  // a chat "typing…" bubble: three bouncing dots; the step is for screen readers
  const typing = el("p", "typing");
  typing.append(el("i"), el("i"), el("i"), el("span", "sr-only", t(text)));
  card.append(typing);
  toChat(card);
}

// ---------- plain-words summary ----------
// One short everyday-language line per result, from the same readouts shown below it.

// Several ways to say each result, so a chat doesn't repeat itself. "up" is split by strength:
// the behavior's glow (its readout's rate against the full-glow rate) picks low / med / high.
// Only the wording varies: every line says the same thing the brain's readout says.
const BEHAVIOR_WORDS = {
  feeding: {
    up: {
      low: ["It's a little curious about eating.", "Its proboscis twitches a little.", "It might want a taste."],
      med: ["It wants to eat.", "It reaches out its proboscis to eat.", "It looks hungry."],
      high: ["It really wants to eat!", "Its proboscis shoots right out!", "It's starving for that!"],
    },
    suppressed: ["It wants to eat, but the bitter taste holds it back.",
      "It reaches to eat, then stops: too bitter.", "Hungry, but the bitterness puts it off."],
  },
  antennal_grooming: {
    up: {
      low: ["It gives its antennae a quick wipe.", "It touches its antennae."],
      med: ["It cleans its antennae.", "It rubs its antennae clean.", "It grooms its antennae with its front legs."],
      high: ["It scrubs its antennae hard!", "It can't stop cleaning its antennae!"],
    },
  },
  escape: {
    up: {
      low: ["It gets a little jumpy.", "It tenses up, ready to go."],
      med: ["It gets ready to fly away.", "It's about to take off!", "It wants to get away."],
      high: ["It jumps to fly away right now!", "Full panic: it takes off!"],
    },
  },
};

BEHAVIOR_WORDS.backing = {
  up: {
    low: ["It starts to lean back.", "It shifts its weight backward a little."],
    med: ["It backs away.", "It walks backward, away from it."],
    high: ["It backs away fast!", "It scrambles backward!"],
  },
};

const STILL_WORDS = {
  bitter: ["It doesn't like that: bitter holds back eating, but there's no movement to see.",
    "It doesn't like that taste, but it doesn't move."],
  heard: ["The fly heard you, but didn't move.", "It heard your voice and stayed still.",
    "Its antennae picked up your voice, but nothing more."],
  none: ["No visible reaction.", "It just stays still."],
};

function strength(glow) {
  const g = Number(glow) || 0;
  return g < 0.5 ? "low" : g < 0.95 ? "med" : "high";  // measured: sugar low/med/high glows 0.39/0.81/1.00
}

// a random line from `list`, never the same one twice in a row for the same `key`
const lastPick = {};
function pick(key, list) {
  if (!Array.isArray(list)) return list;
  let i = Math.floor(Math.random() * list.length);
  if (list.length > 1 && i === lastPick[key]) i = (i + 1) % list.length;
  lastPick[key] = i;
  return list[i];
}

function behaviorWords(b) {
  const w = BEHAVIOR_WORDS[b.id] && BEHAVIOR_WORDS[b.id][b.state];
  if (!w) return null;
  if (Array.isArray(w)) return pick(b.id + ":" + b.state, w);
  const level = strength(b.glow);
  return pick(b.id + ":" + level, w[level]);
}

// `heard`: the plan sent the hearing channel, so a still fly still got the message.
// `bitter`: bitter was sent. Bitter taste has no movement of its own (it only holds back
// feeding), so a still fly that tasted bitter is said not to like it rather than "no reaction".
// `why`: a line saying a Good/Bad feeling was sent as a taste, so a greeting that ends in
// "It wants to eat" makes sense (a fly has no sense for kind words; Good reaches it as sugar).
// Good/Bad sent as a taste, with no real taste word (sweet/disgust) in the message
function tasteWhy(translation) {
  const fs = translation.feelings || [];
  const sends = (id, ch) => fs.some((f) => f.id === id && String(f.sends || "").startsWith(ch));
  if (sends("good", "sugar") && sends("bad", "bitter")) return "Your words felt both nice and a bit mean: to a fly, that's sweet and bitter at once.";
  if (sends("good", "sugar") && !sends("sweet", "sugar")) return "It took your words as nice: to a fly, nice feels like a little sweet taste.";
  if (sends("bad", "bitter") && !sends("disgust", "bitter")) return "It took your words as mean: to a fly, mean feels like a bitter taste.";
  return null;
}

function plainSummary(behaviors, heard, bitter, why) {
  const box = el("div", "plain-summary");
  const active = (behaviors || []).filter((b) => b.state !== "none");
  const lines = active.map((b) => t(behaviorWords(b) ||
    (b.state === "up" ? "{b} switched on." : "{b} was held back."), { b: t(b.label) }));
  const kind = bitter ? "bitter" : heard ? "heard" : "none";
  const none = pick("still:" + kind, STILL_WORDS[kind]);
  box.append(el("p", null, lines.length ? lines.join(" ") : t(none)));
  if (why) box.append(el("p", "plain-why", t(why)));
  return box;
}

// translation.source names the translator ("qwen3:8b (local, Ollama)"); chips have none.
function translationLabel(translation) {
  return translation.source ? t("translated by {src}", { src: translation.source }) : t("You sent a sense directly");
}

// who translated, then one bar per feeling (feelings.js); sense chips only when there are no feelings
function translationChips(translation) {
  const wrap = el("div", "translation");
  wrap.append(el("span", "translation-label", translationLabel(translation)));
  if ((translation.feelings || []).length) {
    wrap.append(feelingBars(translation.feelings));
    for (const f of translation.feelings) {
      if (f.teach) wrap.append(teachRow(f, translation.words || []));
    }
    return wrap;
  }
  const list = el("ul", "chip-list");
  for (const c of translation.channels || []) {
    const ch = channelById(c.id);
    const li = el("li", "chip chip-static");
    const mark = senseMark(c.id, ch);
    if (mark) li.append(mark, document.createTextNode(" "));
    li.append(document.createTextNode(t(c.id) + " · " + t(c.intensity)));
    list.append(li);
  }
  wrap.append(list);
  return wrap;
}

// ---------- teach the fly a word (feeling layer part 2) ----------
// One row per Good/Bad feeling: the AI's suggested word, or any word of the message. A tap runs a
// "This fly's memory" Lab experiment on the server, which decides signal and pairings itself.

let teaching = false;  // one teaching at a time from this page

function setTeachButtons(disabled) {
  for (const b of document.querySelectorAll(".teach-btn")) b.disabled = disabled;
}

function teachRow(feeling, words) {
  const row = el("div", "teach");
  const kind = t(feeling.id === "good" ? "Good" : "Bad");
  const n = feeling.teach.pairings;
  row.append(el("span", "teach-label", t("Teach the fly:")));
  const status = el("p", "teach-status");
  status.setAttribute("aria-live", "polite");
  const choose = (word) => () => teachWord(word, feeling, row, status);
  if (feeling.teach.word) {
    const main = el("button", "teach-btn teach-main",
      t(n === 1 ? "{w} = {k} · {n} pairing" : "{w} = {k} · {n} pairings", { w: feeling.teach.word, k: kind, n }));
    main.type = "button";
    main.addEventListener("click", choose(feeling.teach.word));
    row.append(main);
  }
  const others = words.filter((w) => w !== feeling.teach.word);
  if (others.length) {
    row.append(el("span", "teach-or", t(feeling.teach.word ? "or pick another word:" : "pick a word:")));
    for (const w of others) {
      const b = el("button", "teach-btn teach-word", w);
      b.type = "button";
      b.setAttribute("aria-label", t("Teach {w} = {k}", { w, k: kind }));
      b.addEventListener("click", choose(w));
      row.append(b);
    }
  }
  row.append(status);
  if (teaching) row.querySelectorAll(".teach-btn").forEach((b) => { b.disabled = true; });
  return row;
}

function learnedLine(word, result) {
  const pi = Number(result && result.pi_vs_air) || 0;
  const verb = t(pi > 0.1 ? "approaches" : pi < -0.1 ? "avoids" : "ignores");
  return t("The fly learned: {v} '{w}' (PI {pi}) · saved to its memory · ", { v: verb, w: word, pi: fmtSigned(pi) });
}

// the server's reason: a string from the Lab, or pydantic's list ("String should have at most 30 characters")
function refusal(detail) {
  if (typeof detail === "string") return detail;
  const first = Array.isArray(detail) && detail[0] && detail[0].msg;
  return first ? String(first).replace(/^Value error, /, "") : t("The Lab refused that word.");
}

async function teachWord(word, feeling, row, status) {
  if (teaching) return;
  teaching = true;
  setTeachButtons(true);
  status.className = "teach-status";
  status.textContent = t("Teaching… (saves to the fly's memory)");
  try {
    const r = await fetch("/api/lab/teach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ word, feeling: feeling.id, percent: feeling.percent }),
    });
    if (r.status === 503) throw new Error(t("The Lab isn't available right now."));
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(refusal(data.detail));
    for (;;) {
      await new Promise((res) => setTimeout(res, 700));
      const jr = await fetch("/api/lab/jobs/" + encodeURIComponent(data.job_id));
      if (!jr.ok) throw new Error(t("Lost track of the teaching job."));
      const job = await jr.json();
      if (job.state === "queued") { status.textContent = t("Waiting for the Lab…"); continue; }
      if (job.state === "running") { status.textContent = t("Teaching… (saves to the fly's memory)"); continue; }
      if (job.state === "failed") throw new Error(job.error || t("Teaching failed."));
      if (!job.vault_note) throw new Error(t("Teaching didn't finish; nothing was saved."));
      status.replaceChildren(document.createTextNode(learnedLine(word, job.result)));
      const link = el("a", null, t("See it in the Lab"));
      link.href = "lab.html";
      status.append(link);
      status.classList.add("teach-done");
      break;
    }
  } catch (e) {
    status.textContent = e.message;
    status.classList.add("teach-error");
  } finally {
    teaching = false;
    setTeachButtons(false);
  }
}

function behaviorLine(b) {
  const p = el("p", "behavior behavior-" + b.state);
  const name = el("span", "behavior-name");
  name.append(el("strong", null, t(b.label)),
    el("span", "tag tag-" + b.state, t(b.state === "up" ? "active" : "suppressed")));
  // the firing numbers live under Details, so this row stays readable
  p.append(name);
  return p;
}

function detailsBlock(res) {
  const details = el("details", "details");
  details.append(el("summary", null, t("Details")));

  const reading = res.reading;
  if (reading) {
    // every readout, including behaviors that stayed below threshold
    const h = el("h3", null, t("Behavior readouts"));
    const ul = el("ul", "plain");
    for (const b of reading.behaviors) {
      const li = el("li");
      li.append(el("span", null, t(b.label) + " — " + t(b.state === "up" ? "active" : b.state) + (b.state === "up" ? " (glow " + Number(b.glow).toFixed(2) + ")" : "")));
      for (const r of b.readout || []) {
        li.append(el("div", "mono small",
          r.name + ": " + fmtHz(r.rate_hz) + " ± " + fmtHz(r.std_hz) + " Hz, baseline " + fmtHz(r.baseline_hz) + " Hz"));
      }
      ul.append(li);
    }
    details.append(h, ul);

    if (reading.top_neurons && reading.top_neurons.length) {
      details.append(el("h3", null, t("Top {n} neurons by change", { n: reading.top_neurons.length })));
      const scroller = el("div", "table-scroll");
      const table = el("table", "neurons");
      const thead = el("thead");
      const tr = el("tr");
      for (const col of ["Cell type", "Root ID", "Rate (Hz)", "Δ vs baseline"]) {
        const th = el("th", null, t(col));
        th.scope = "col";
        tr.append(th);
      }
      thead.append(tr);
      const tbody = el("tbody");
      for (const n of reading.top_neurons) {
        const row = el("tr");
        row.append(
          el("td", null, n.cell_type || "—"),
          el("td", "mono", n.root_id),
          el("td", "num", fmtHz(n.rate_hz)),
          el("td", "num " + (n.delta_hz < 0 ? "neg" : "pos"), fmtDelta(n.delta_hz)),
        );
        tbody.append(row);
      }
      table.append(thead, tbody);
      scroller.append(table);
      details.append(scroller);
    }
  }

  if (res.sim_info) {
    const s = res.sim_info;
    details.append(el("h3", null, t("Simulation")));
    details.append(el("p", "mono small",
      s.trials + " trials · " + fmtHz(s.sim_ms) + " ms simulated · " +
      Number(s.wall_s).toFixed(2) + " s wall · " + (s.cached ? "cached" : "fresh run")));
  }

  if (res.citations && res.citations.length) {
    details.append(el("h3", null, t("Citations")));
    const ul = el("ul", "plain small");
    for (const c of res.citations) ul.append(el("li", null, c));
    details.append(ul);
  }

  if (res.notes && res.notes.length) {
    details.append(el("h3", null, t("Notes")));
    const ul = el("ul", "plain small");
    for (const n of res.notes) ul.append(el("li", null, t(n)));
    details.append(ul);
  }
  return details;
}

function examplePrompts() {
  const ul = el("ul", "examples");
  for (const ch of channels) {
    const li = el("li");
    const btn = el("button", "chip chip-example");
    btn.type = "button";
    const mark = senseMark(ch.id, ch);
    if (mark) btn.append(mark);
    btn.append(document.createTextNode(" " + t(ch.example)));
    btn.addEventListener("click", () => sendMessage(t(ch.example)));
    li.append(btn);
    ul.append(li);
  }
  return ul;
}

function fmtSigned(x) {
  const n = Number(x) || 0;
  return (n < 0 ? "−" : "+") + Math.abs(n).toFixed(2);
}

// one line per learned word found in the message (spec §9, chat integration)
// what a remembered word means, in plain words (the PI numbers stay under Details)
const MEMORY_WORDS = {
  approach: "It remembers '{w}' from the Lab: it likes it.",
  avoid: "It remembers '{w}' from the Lab: it stays away from it.",
  neutral: "It remembers '{w}' from the Lab, but has no feeling about it.",
};

function memoryLines(memories) {
  const box = el("div", "memories");
  for (const m of memories) {
    box.append(el("p", "memory-line", t("Remembers '{w}' → {v} (PI {pi}) — Lab memory-centre model",
      { w: m.word, v: t(m.valence), pi: fmtSigned(m.pi_vs_air) })));
  }
  return box;
}

// the brain's pick among the answers trained in the Lab (design 2026-11-21-train-to-answer)
function answerBlock(a) {
  const box = el("div", "answer-block");
  const n = Number(a.n) || 0;
  const votes = Number((a.counts || {})[a.winner]) || 0;
  const word = el("p", "answer-word", t("The fly answers:") + " ");
  word.append(el("strong", null, a.winner));
  box.append(word, el("p", "answer-votes", t("{a} of {n} flies picked it", { a: votes, n })));
  return box;
}

// the vote bars and how the answer was found: under Details
function answerDetail(a) {
  const box = el("div", "answer-detail");
  const n = Number(a.n) || 0;
  const bars = el("ul", "answer-bars");
  bars.setAttribute("aria-hidden", "true");  // the line above says it in words
  for (const [opt, count] of Object.entries(a.counts || {})) {
    const li = el("li");
    const bar = el("span", "bar");
    const fill = el("i");
    fill.style.width = (n ? (100 * (Number(count) || 0)) / n : 0) + "%";
    bar.append(fill);
    li.append(el("span", null, opt), bar, el("span", "num", count));
    bars.append(li);
  }
  box.append(bars, el("p", "answer-how",
    t("The app found '{cue}' in your message; the brain chose from the answers you trained.", { cue: a.cue })));
  return box;
}

// response: the JSON from /api/talk or /api/stimulate.
function renderCard(response, card) {
  card = renderBody(response, card);
  const activity = response && !response.error && response.activity;
  card._activity = activity && !window.brainMapUnavailable && typeof window.openBrainMap === "function" ? activity : null;
  const answer = response && !response.error && response.answer;
  if (answer && answer.winner) {
    const panel = card.querySelector(":scope > .specimen");
    card.insertBefore(answerBlock(answer), panel ? panel.nextSibling : card.firstChild);
    card.append(answerDetail(answer));
  }
  const memories = (response && response.memories) || [];
  if (memories.length) {
    const lines = memoryLines(memories);
    const note = el("div", "memory-note");
    for (const m of memories) note.append(el("p", null, t(MEMORY_WORDS[m.valence] || MEMORY_WORDS.neutral, { w: m.word })));
    const summary = card.querySelector(":scope > .plain-summary");
    if (summary) summary.after(note);
    else card.append(note);
    const details = card.querySelector(":scope > .details");
    if (details) card.insertBefore(lines, details);
    else card.append(lines);
  }
  toChat(card);
  return card;
}

// ---------- chat bubble: small fly avatar, short reply, the rest behind a hold menu ----------

// What stays in the bubble; everything else waits under "Details" in the hold menu.
const BUBBLE_KEEP = ".plain-summary, .answer-block, .memory-note, .adapt-note, .status:not(.status-threshold), .reason, .typing";
let holdHintShown = false;

function toChat(card) {
  const row = card.parentElement;
  row.querySelector(":scope > .specimen")?.remove();
  const panel = card.querySelector(":scope > .specimen");
  if (panel) {
    panel.classList.add("avatar");
    row.prepend(panel);
  }
  if (card.classList.contains("card-thinking")) return;
  const more = el("div", "more");
  for (const child of [...card.children]) if (!child.matches(BUBBLE_KEEP)) more.append(child);
  if (more.children.length) card.append(more);
  card.tabIndex = 0;
  card.setAttribute("aria-haspopup", "menu");
  const touch = window.matchMedia("(pointer: coarse)").matches;
  card.title = t(touch ? "Press and hold for more" : "Right-click or press Enter for more");
  if (!holdHintShown) {
    holdHintShown = true;
    row.after(el("p", "hold-hint", t(touch ? "Press and hold a reply to see its brain or details."
      : "Right-click a reply (or focus it and press Enter) to see its brain or details.")));
  }
}

let menu = null;

function closeMenu() {
  if (!menu) return;
  const opener = menu._card;
  menu.remove();
  menu = null;
  opener?.classList.remove("held");
}

function openMenu(card, x, y) {
  closeMenu();
  menu = el("div", "msg-menu");
  menu.setAttribute("role", "menu");
  menu._card = card;
  card.classList.add("held");
  const item = (iconName, label, fn) => {
    const b = el("button", null, label.replace(/\s*🧠$/u, ""));
    b.type = "button";
    b.tabIndex = -1;  // arrow keys move between items (menu pattern); Tab leaves the menu
    b.setAttribute("role", "menuitem");
    b.prepend(icon(iconName));
    b.addEventListener("click", () => { closeMenu(); fn(); });
    menu.append(b);
  };
  if (card._activity) item("brain", t("See the brain 🧠"), () => window.openBrainMap(card._activity, card));
  if (card.querySelector(":scope > .more")) item("list", t("Details"), () => openDetails(card));
  item("copy", t("Copy text"), () => navigator.clipboard?.writeText(
    [...card.querySelectorAll(":scope > :not(.more)")].map((n) => n.innerText).join("\n")));
  menu.addEventListener("keydown", (e) => {
    const items = [...menu.querySelectorAll("button")];
    const i = items.indexOf(document.activeElement);
    const go = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: items.length - 1 }[e.key];
    if (go !== undefined) { e.preventDefault(); items[(go + items.length) % items.length].focus(); }
    if (e.key === "Tab") { const c = menu._card; closeMenu(); c.focus(); }
  });
  document.body.append(menu);
  const r = card.getBoundingClientRect();
  const w = menu.offsetWidth, h = menu.offsetHeight;
  const left = Math.min(Math.max(8, x ?? r.left), window.innerWidth - w - 8);
  const top = (y ?? r.bottom) + h + 8 > window.innerHeight ? Math.max(8, (y ?? r.top) - h - 8) : (y ?? r.bottom) + 8;
  menu.style.left = left + "px";
  menu.style.top = top + "px";
  menu.querySelector("button").focus();
}

// Details open in a sheet with its own scroll (a bottom sheet on phones), so the chat
// doesn't grow. The reply's .more block moves in and goes back on close, keeping its buttons.
function openDetails(card) {
  const more = card.querySelector(":scope > .more");
  const backdrop = el("div", "sheet-backdrop");
  const sheet = el("div", "sheet");
  sheet.setAttribute("role", "dialog");
  sheet.setAttribute("aria-modal", "true");
  sheet.setAttribute("aria-label", t("Details"));
  const head = el("div", "sheet-head");
  const close = el("button", "sheet-close", "✕");
  close.type = "button";
  close.setAttribute("aria-label", t("Close"));
  const summary = card.querySelector(":scope > .plain-summary p");
  head.append(el("strong", null, summary ? summary.textContent : t("Details")), close);
  const body = el("div", "sheet-body");
  body.append(more);
  sheet.append(el("i", "sheet-grip"), head, body);
  backdrop.append(sheet);
  const others = [...document.body.children].filter((n) => !n.inert);
  for (const n of others) n.inert = true;  // keyboard focus stays in the sheet
  document.body.append(backdrop);
  document.body.classList.add("sheet-open");
  const done = () => {
    for (const n of others) n.inert = false;
    card.append(more);
    backdrop.remove();
    document.body.classList.remove("sheet-open");
    document.removeEventListener("keydown", onKey);
    card.focus();
  };
  const onKey = (e) => { if (e.key === "Escape") done(); };
  close.addEventListener("click", done);
  backdrop.addEventListener("click", (e) => { if (e.target === backdrop) done(); });
  document.addEventListener("keydown", onKey);
  close.focus();
}

function replyCard(target) {
  const card = target.closest?.(".msg-fly > .card");
  return card && !card.classList.contains("card-thinking") && !card.classList.contains("card-welcome") ? card : null;
}

let hold = null;
thread.addEventListener("pointerdown", (e) => {
  const card = replyCard(e.target);
  if (!card || e.button !== 0 || e.target.closest("button, a, input, summary, select")) return;
  card.classList.add("pressing");
  hold = { card, x: e.clientX, y: e.clientY,
    timer: setTimeout(() => { card.classList.remove("pressing"); hold.fired = true; openMenu(card, hold.x, hold.y); }, 450) };
});
const endHold = (e) => {
  if (!hold) return;
  if (e.type === "pointermove" && Math.hypot(e.clientX - hold.x, e.clientY - hold.y) < 10) return;
  clearTimeout(hold.timer);
  hold.card.classList.remove("pressing");
  hold = null;
};
for (const ev of ["pointerup", "pointercancel", "pointermove"]) thread.addEventListener(ev, endHold);
thread.addEventListener("contextmenu", (e) => {
  const card = replyCard(e.target);
  if (!card) return;
  e.preventDefault();
  if (!menu) openMenu(card, e.clientX, e.clientY);
});
thread.addEventListener("keydown", (e) => {
  const card = replyCard(e.target);
  if (card && e.target === card && (e.key === "Enter" || e.key === " " || e.key === "ContextMenu")) {
    e.preventDefault();
    openMenu(card);
  }
});
document.addEventListener("pointerdown", (e) => { if (menu && !menu.contains(e.target)) closeMenu(); }, true);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && menu) { const c = menu._card; closeMenu(); c.focus(); }
});
window.addEventListener("scroll", closeMenu, { passive: true });

function renderBody(response, card) {
  if (!card) card = newCard();
  const res = response || {};
  card.replaceChildren();
  card.removeAttribute("aria-busy");
  const fly = makeFly();
  const panel = specimen(fly, "Simulated");
  card.append(panel);

  const translation = res.translation || { channels: [], unmapped: null };

  if (res.error) {
    card.className = "card card-error";
    const reason = String(res.error);
    card.append(el("p", "status status-error",
      t("Something went wrong: {r}", { r: t(reason) + (/[.!?…]$/.test(reason) || LANG === "th" ? "" : ".") })));
    fly.setAttribute("aria-label", "Fly illustration: no result");
    panel.querySelector(".spec-live").textContent = t("No result");
    return card;
  }

  if (res.reading == null && (translation.feelings || []).length) {
    card.className = "card card-feelings-only";
    card.append(el("p", "status", t("Your words had feelings, but none a fly can feel yet, so nothing was sent to its brain.")));
    card.append(translationChips(translation));
    fly.setAttribute("aria-label", "Fly illustration: nothing sent");
    panel.querySelector(".spec-live").textContent = t("Nothing sent");
    return card;
  }

  if (res.reading == null && translation.unmapped) {
    card.className = "card card-unsensed";
    card.append(el("p", "status", t("The fly can't sense that.")));
    card.append(el("p", "reason", t(translation.unmapped)));
    if (translation.source) card.append(el("p", "hint", translationLabel(translation)));
    card.append(el("p", "hint", t("The model only has the inputs below. Try one of these:")));
    card.append(examplePrompts());
    fly.setAttribute("aria-label", "Fly illustration: nothing sensed");
    panel.querySelector(".spec-live").textContent = t("Nothing sensed");
    return card;
  }

  if (!res.reading) {
    card.className = "card card-error";
    card.append(el("p", "status status-error", t("No reading came back.")));
    return card;
  }

  applyBehaviors(fly, res.reading.behaviors || []);
  const sent = (translation.channels || []).map((c) => c.id);
  card.append(plainSummary(res.reading.behaviors, sent.includes("hearing"), sent.includes("bitter"), tasteWhy(translation)));
  // sensory adaptation (flybrain/service.py): a sense repeated within 2 minutes arrives weaker
  const adapted = translation.adapted || [];
  if (adapted.length) {
    const names = adapted.map((a) => { const ch = channelById(a.id); return ch ? t(ch.label).toLowerCase() : a.id; });
    card.append(el("p", "adapt-note", t("It's getting used to {s}: you sent it {n} times in the last 2 minutes, so it feels weaker.",
      { s: names.join(t(" and ")), n: Math.max(...adapted.map((a) => a.repeats)) + 1 })));
  }
  card.append(translationChips(translation));
  if (res.notes && res.notes.length) {
    for (const n of res.notes) card.append(el("p", "note", t(n)));
  }

  const active = (res.reading.behaviors || []).filter((b) => b.state !== "none");
  if (active.length === 0) {
    card.className = "card card-nothing";
    card.append(el("p", "status status-threshold", t("No behavior crossed the threshold.")));
  } else {
    card.className = "card card-reading";
    for (const b of active) card.append(behaviorLine(b));
  }
  card.append(detailsBlock(res));
  return card;
}

// ---------- network ----------

function setBusy(on) {
  busy = on;
  for (const b of document.querySelectorAll(".chip-channel, .chip-example, #send")) b.disabled = on;
}

// typed: a message for the translator (/api/talk), not a chip.
async function post(path, body, card, typed) {
  setBusy(true);
  try {
    showThinking(card, typed ? "translating…" : "simulating 138,584 neurons…");
    scrollToEnd();
    let res;
    try {
      const r = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (r.status === 422) {
        res = { error: "the server rejected that input (it must be 1–500 characters)" };
      } else if (!r.ok) {
        res = { error: t("server error (HTTP {s})", { s: r.status }) };
      } else {
        res = await r.json();
      }
    } catch (e) {
      res = { error: "could not reach the server" };
    }
    renderCard(res, card);
    scrollToEnd();
  } finally {
    setBusy(false);
  }
}

function sendMessage(text) {
  if (busy) {
    formError.textContent = t("Wait for the current simulation to finish.");
    return false;
  }
  const message = String(text).trim();
  const length = [...message].length; // code points, as the server counts characters
  if (length < 1 || length > MAX_LEN) {
    formError.textContent = length < 1
      ? t("Type a message first.")
      : t("Keep it to {n} characters.", { n: MAX_LEN });
    textarea.focus();
    return false;
  }
  formError.textContent = "";
  addUserBubble(message, "text");
  post("/api/talk", { message }, newCard(), true);
  return true;
}

function stimulate(ch) {
  if (busy) return;
  const intensity = ch.chip_intensity || "med";
  addUserBubble(t(ch.label) + " · " + t(intensity), "stim", senseMark(ch.id, ch));
  post("/api/stimulate", { channels: [{ id: ch.id, intensity }] }, newCard(), false);
}

// ---------- wiring ----------

function updateCounter() {
  const n = [...textarea.value].length;
  counter.textContent = n + " / " + MAX_LEN;
  form.classList.toggle("typed", n > 0);  // phones show the counter only once you type
}

// phones get a short placeholder so the box stays one line
const PHONE = window.matchMedia("(max-width: 600px)");
function fitPlaceholder() {
  textarea.placeholder = t(PHONE.matches ? "Say something to the fly…" : "Say something to the fly, e.g. here's some sugar water");
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (sendMessage(textarea.value)) {
    textarea.value = "";
    fitTextarea();
    updateCounter();
  }
});

// the box grows with what you type (up to ~6 lines), then scrolls inside
function fitTextarea() {
  textarea.style.height = "auto";
  textarea.style.height = Math.min(textarea.scrollHeight + 2, 160) + "px";
}

textarea.addEventListener("input", () => {
  updateCounter();
  fitTextarea();
  if (formError.textContent) formError.textContent = "";
});

textarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});

async function loadChannels() {
  try {
    const r = await fetch("/api/channels");
    if (!r.ok) throw new Error("HTTP " + r.status);
    channels = await r.json();
  } catch (e) {
    chipsBox.append(el("span", "form-error", t("Could not load channels.")));
    return;
  }
  for (const ch of channels) {
    const btn = el("button", "chip chip-channel");
    btn.type = "button";
    const mark = senseMark(ch.id, ch);
    if (mark) btn.append(mark);
    btn.append(document.createTextNode(" " + t(ch.label)));
    if (ch.note) btn.title = t(ch.note);
    btn.addEventListener("click", () => stimulate(ch));
    chipsBox.append(btn);
  }
  addWelcome();
}

// the first card in the chat: an idle fly, starter messages and a way into the Lab
function addWelcome() {
  const card = newCard();
  card.className = "card card-welcome";
  card.parentElement.className = "msg msg-welcome";  // a note in the middle of the chat, not a fly reply
  const body = el("div", "welcome-body");
  body.append(el("h2", null, t("Say hi to the fly")),
    el("p", "hint", t("Tap a message to start, or type your own below.")),
    examplePrompts());
  const lab = el("a", "welcome-lab", t("Teach it a word in the Lab →"));
  lab.href = "lab.html";
  body.append(lab);
  card.append(body);
}

loadChannels();
updateCounter();
fitPlaceholder();
fitTextarea();
window.addEventListener("resize", () => { fitPlaceholder(); fitTextarea(); });
