"use strict";

// Settings drawer (both pages): translator choice, Ollama model, online API, Claude key, test.
// API keys are sent to the server once and never come back; the page only learns "key set".
// Server text is inserted with textContent; the static markup below holds no server data.

(function () {
  const opener = document.getElementById("settings-open");
  if (!opener) return;

  const TRANSLATORS = [
    ["auto", t("Auto"), t("Picks for you: Claude if a key is set, else Ollama, else a local AI app, else the online API, else keywords.")],
    ["ollama", t("Ollama"), t("Ollama (local). Free and private: a model running on this computer with Ollama.")],
    ["local", t("Local app"), t("Local AI app. Free and private: a model loaded in LM Studio, Jan or llama.cpp on this computer. No key needed.")],
    ["openai", t("Online API"), t("Online API (OpenAI-compatible): OpenAI, Groq, OpenRouter and others. Needs a base URL, model and key.")],
    ["claude", t("Claude"), t("Anthropic's Claude: needs an API key.")],
    ["keyword", t("Keywords"), t("Free and instant: matches English and Thai word lists. No AI.")],
  ];
  const KEY_HELP = t("Saved only on this computer (.env.flybrain.json, not uploaded).");
  const FIELDS = ["translator", "ollama_host", "ollama_model", "local_base_url", "local_model",
    "openai_base_url", "openai_model", "openai_api_key", "anthropic_api_key"];
  const LOCAL_MISSING = t("No local AI app found — open LM Studio or Jan, load a model and start its local server, then refresh");

  const SVG = (paths) => '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">' + paths + "</svg>";
  const X = SVG(ICON_PATHS.x);              // icons.js, loaded before this file
  const REFRESH = SVG(ICON_PATHS.refresh);

  function choices() {
    return TRANSLATORS.map(([v, name]) =>
      '<label class="seg-item"><input type="radio" name="translator" value="' + v + '" aria-describedby="tr-help">' +
      name + "</label>").join("");
  }

  function keyBlock(field, label) {
    return '<div class="field" data-key="' + field + '">' +
      '<label for="s-' + field + '">' + t(label) + "</label>" +
      '<input id="s-' + field + '" name="' + field + '" type="password" autocomplete="off" spellcheck="false" ' +
      'maxlength="300" aria-describedby="s-' + field + '-help s-' + field + '-err">' +
      '<p class="key-saved" hidden><strong>' + t("Key saved ✓") + '</strong>' +
      '<button type="button" class="ghost danger remove-key" data-field="' + field + '">' + t("Remove key") + '</button></p>' +
      '<p class="key-env helper" hidden>' + t("A key is set in the environment.") + '</p>' +
      '<p class="helper" id="s-' + field + '-help">' + KEY_HELP + "</p>" +
      '<p class="field-error" id="s-' + field + '-err"></p></div>';
  }

  function textField(field, label, type, extra) {
    return '<div class="field"><label for="s-' + field + '">' + t(label) + "</label>" +
      '<input id="s-' + field + '" name="' + field + '" type="' + type + '" maxlength="300" autocomplete="off" ' +
      'spellcheck="false" aria-describedby="s-' + field + '-err"' + (extra || "") + ">" +
      '<p class="field-error" id="s-' + field + '-err"></p></div>';
  }

  const backdrop = document.createElement("div");
  backdrop.className = "drawer-backdrop";
  backdrop.hidden = true;
  const drawer = document.createElement("div");
  drawer.id = "settings";
  drawer.className = "drawer";
  drawer.hidden = true;
  drawer.setAttribute("role", "dialog");
  drawer.setAttribute("aria-modal", "true");
  drawer.setAttribute("aria-labelledby", "settings-title");
  drawer.innerHTML =
    '<div class="drawer-head"><h2 id="settings-title">' + t("Settings") + '</h2>' +
    '<button type="button" class="icon-btn" id="settings-close" aria-label="' + t("Close settings") + '">' + X + "</button></div>" +
    '<form id="settings-form" class="drawer-body" novalidate>' +
    // language lives here too (on phones it is the only place: the nav button is hidden there)
    '<fieldset class="set-card"><legend>' + t("Language") + '</legend><div class="seg seg-2" role="group">' +
    '<button type="button" class="seg-item" data-lang="th" lang="th" aria-pressed="' + (LANG === "th") + '">ไทย</button>' +
    '<button type="button" class="seg-item" data-lang="en" lang="en" aria-pressed="' + (LANG !== "th") + '">English</button>' +
    "</div></fieldset>" +
    '<fieldset class="set-card"><legend>' + t("Translate with") + '</legend>' +
    '<p class="active-line" aria-live="polite"><i class="live-dot" aria-hidden="true"></i>' + t("Currently using:") + ' <strong id="settings-active">…</strong></p>' +
    '<div class="seg">' + choices() + "</div>" +
    '<p class="choice-help" id="tr-help"></p>' +
    '<p class="field-error" id="s-translator-err"></p></fieldset>' +
    '<section data-for="ollama" aria-labelledby="s-ollama-title"><h3 id="s-ollama-title">' + t("Ollama (local)") + '</h3>' +
    '<div class="field"><label for="s-ollama_model">' + t("Model") + '</label><div class="field-row">' +
    '<select id="s-ollama_model" name="ollama_model" aria-describedby="s-ollama-status s-ollama_model-err"></select>' +
    '<button type="button" class="ghost" id="ollama-refresh">' + REFRESH + t("Refresh") + "</button></div>" +
    '<p class="helper" id="s-ollama-status" aria-live="polite"></p>' +
    '<p class="field-error" id="s-ollama_model-err"></p></div>' +
    '<details class="advanced"><summary>' + t("Advanced") + '</summary>' +
    textField("ollama_host", "Ollama host", "url", ' placeholder="http://127.0.0.1:11434"') + "</details></section>" +
    '<section data-for="local" aria-labelledby="s-local-title"><h3 id="s-local-title">' + t("Local AI app") + '</h3>' +
    '<p class="helper">' + t("In LM Studio, Jan or llama.cpp: load a model and start its local server.") + '</p>' +
    '<div class="preset-row" id="local-presets" role="group" aria-label="' + t("Fill in the address for") + '"></div>' +
    textField("local_base_url", "App address", "url", ' placeholder="' + t("Found automatically") + '"') +
    '<div class="field"><label for="s-local_model">' + t("Model") + '</label><div class="field-row">' +
    '<select id="s-local_model" name="local_model" aria-describedby="s-local-status s-local_model-err"></select>' +
    '<button type="button" class="ghost" id="local-refresh">' + REFRESH + t("Refresh") + "</button></div>" +
    '<p class="helper" id="s-local-status" aria-live="polite"></p>' +
    '<p class="field-error" id="s-local_model-err"></p></div></section>' +
    '<section data-for="openai" aria-labelledby="s-openai-title"><h3 id="s-openai-title">' + t("Online API (OpenAI-compatible)") + '</h3>' +
    textField("openai_base_url", "Base URL", "url", ' placeholder="https://api.openai.com/v1"') +
    textField("openai_model", "Model", "text") +
    keyBlock("openai_api_key", "API key") + "</section>" +
    '<section data-for="claude" aria-labelledby="s-claude-title"><h3 id="s-claude-title">Claude</h3>' +
    keyBlock("anthropic_api_key", "API key (optional)") + "</section>" +
    '<div class="test-result" id="settings-test-result" aria-live="polite"></div>' +
    "</form>" +
    '<div class="drawer-foot">' +
    '<p class="settings-status" id="settings-status" role="status" aria-live="polite"></p>' +
    '<button type="button" class="ghost" id="settings-test">' + t("Test translator") + '</button>' +
    '<button type="submit" class="send" id="settings-save" form="settings-form">' + t("Save") + '</button></div>';
  document.body.append(backdrop, drawer);

  const $ = (sel) => drawer.querySelector(sel);
  for (const b of drawer.querySelectorAll("[data-lang]")) {
    b.addEventListener("click", () => {
      if (b.dataset.lang === LANG) return;
      try { localStorage.setItem("fly-lang", b.dataset.lang); } catch (e) { /* stays as it is */ }
      location.reload();
    });
  }
  const form = $("#settings-form");
  const statusEl = $("#settings-status");
  const activeEl = $("#settings-active");
  const modelSelect = $("#s-ollama_model");
  const localSelect = $("#s-local_model");
  const localStatus = $("#s-local-status");
  const ollamaStatus = $("#s-ollama-status");
  const saveBtn = $("#settings-save");
  const testBtn = $("#settings-test");
  const testResult = $("#settings-test-result");

  let view = null;          // last GET/POST /api/settings
  const dirty = new Set();  // fields the person changed (only these are sent)
  let lastFocus = null;
  let hideTimer = null;     // close() hides after its animation; open() cancels a pending hide

  // ---------- open / close, focus trap ----------

  function focusables() {
    return [...drawer.querySelectorAll("button, input, select, summary, [href], [tabindex]:not([tabindex='-1'])")]
      .filter((n) => !n.disabled && n.offsetParent !== null);
  }

  function setInert(on) {
    for (const node of document.body.children) {
      if (node !== drawer && node !== backdrop && node.tagName !== "SCRIPT" && node.tagName !== "TEMPLATE") node.inert = on;
    }
  }

  function open() {
    clearTimeout(hideTimer);
    lastFocus = document.activeElement;
    backdrop.hidden = false;
    drawer.hidden = false;
    opener.setAttribute("aria-expanded", "true");
    setInert(true);
    requestAnimationFrame(() => { backdrop.classList.add("open"); drawer.classList.add("open"); });
    const checked = drawer.querySelector('input[name="translator"]:checked');
    (checked || $("#settings-close")).focus();
    load();
  }

  function close() {
    backdrop.classList.remove("open");
    drawer.classList.remove("open");
    opener.setAttribute("aria-expanded", "false");
    setInert(false);
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    hideTimer = setTimeout(() => { drawer.hidden = true; backdrop.hidden = true; }, reduce ? 0 : 250);
    (lastFocus && lastFocus.isConnected ? lastFocus : opener).focus();
  }

  opener.addEventListener("click", open);
  $("#settings-close").addEventListener("click", close);
  backdrop.addEventListener("click", close);
  // on document, not the drawer: focus can fall to <body> while a busy button is disabled
  document.addEventListener("keydown", (e) => {
    if (drawer.hidden || !drawer.classList.contains("open")) return;
    if (e.key === "Escape") {
      e.preventDefault();
      close();
      return;
    }
    if (e.key !== "Tab") return;
    const items = focusables();
    if (!items.length) return;
    const first = items[0], last = items[items.length - 1];
    if (!drawer.contains(document.activeElement)) { e.preventDefault(); (e.shiftKey ? last : first).focus(); }
    else if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });

  // ---------- render ----------

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle("error", !!isError);
  }

  function clearErrors() {
    for (const p of drawer.querySelectorAll(".field-error")) p.textContent = "";
    for (const i of drawer.querySelectorAll("[aria-invalid]")) i.removeAttribute("aria-invalid");
  }

  // only the chosen translator's settings are shown
  function showFor(value) {
    const tr = TRANSLATORS.find((x) => x[0] === value);
    $("#tr-help").textContent = tr ? tr[2] : "";
    for (const sec of drawer.querySelectorAll("section[data-for]")) sec.hidden = sec.dataset.for !== value;
  }

  function fieldError(field, msg) {
    const sec = ($("#s-" + field) || drawer).closest("section[data-for]");
    if (sec) sec.hidden = false;
    const p = $("#s-" + field + "-err");
    if (p) p.textContent = msg;
    const input = $("#s-" + field);
    if (input) input.setAttribute("aria-invalid", "true");
  }

  function render(v) {
    view = v;
    dirty.clear();
    activeEl.textContent = v.active || t("unknown");
    for (const r of drawer.querySelectorAll('input[name="translator"]')) r.checked = r.value === v.translator;
    showFor(v.translator);
    $("#s-ollama_host").value = v.ollama_host || "";
    $("#s-openai_base_url").value = v.openai_base_url || "";
    $("#s-openai_model").value = v.openai_model || "";
    $("#s-local_base_url").value = v.local_base_url || "";
    setModelOptions(lastModels, v.ollama_model);
    setLocalOptions(lastLocal, v.local_model);
    const presetBox = $("#local-presets");
    if (!presetBox.children.length) {
      for (const p of v.local_presets || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "ghost preset";
        b.dataset.url = p.url;
        b.textContent = p.name;
        presetBox.append(b);
      }
    }
    for (const field of ["openai_api_key", "anthropic_api_key"]) {
      const box = drawer.querySelector('[data-key="' + field + '"]');
      const source = (v.sources || {})[field];
      box.querySelector("input").value = "";   // never prefilled
      box.querySelector(".key-saved").hidden = !(v[field + "_set"] && source === "file");
      box.querySelector(".key-env").hidden = !(v[field + "_set"] && source === "env");
    }
  }

  let lastModels = [];
  function setModelOptions(models, current) {
    lastModels = models;
    modelSelect.replaceChildren();
    const names = [...models];
    if (current && !names.includes(current)) names.unshift(current);
    for (const name of names) {
      const o = document.createElement("option");
      o.value = name;
      o.textContent = models.includes(name) || !models.length ? name : t("{m} (not installed)", { m: name });
      modelSelect.append(o);
    }
    if (current) modelSelect.value = current;
  }

  let lastLocal = [];
  function setLocalOptions(models, current) {
    lastLocal = models;
    localSelect.replaceChildren();
    const first = document.createElement("option");
    first.value = "";
    first.textContent = t("First loaded model");
    localSelect.append(first);
    const names = [...models];
    if (current && !names.includes(current)) names.unshift(current);
    for (const name of names) {
      const o = document.createElement("option");
      o.value = name;
      o.textContent = models.includes(name) || !models.length ? name : t("{m} (not loaded)", { m: name });
      localSelect.append(o);
    }
    localSelect.value = current || "";
  }

  // ---------- network ----------

  async function load() {
    setStatus(t("Loading…"));
    try {
      const r = await fetch("/api/settings");
      if (!r.ok) throw new Error("HTTP " + r.status);
      render(await r.json());
      setStatus("");
    } catch (e) {
      setStatus(t("Could not load settings."), true);
    }
    refreshModels();
    refreshLocal();
  }

  async function refreshLocal() {
    const btn = $("#local-refresh");
    const typed = $("#s-local_base_url").value.trim();
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    localStatus.textContent = t("Looking for a local AI app…");
    const current = dirty.has("local_model") ? localSelect.value : view && view.local_model;
    try {
      const r = await fetch("/api/settings/local-models" + (typed ? "?base_url=" + encodeURIComponent(typed) : ""));
      if (r.status === 422) {
        setLocalOptions([], current);
        fieldError("local_base_url", t("Must be an app on this computer (http://127.0.0.1:…)"));
        localStatus.textContent = "";
        return;
      }
      const data = await r.json();
      setLocalOptions(data.reachable ? data.models : [], current);
      if (!data.reachable) localStatus.textContent = LOCAL_MISSING;
      else if (!data.models.length) localStatus.textContent = t("The app is running at {u} but has no model loaded.", { u: data.base_url });
      else localStatus.textContent = t(data.models.length === 1 ? "{n} model loaded at {u}." : "{n} models loaded at {u}.",
        { n: data.models.length, u: data.base_url });
    } catch (e) {
      localStatus.textContent = LOCAL_MISSING;
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
    }
  }

  async function refreshModels() {
    const btn = $("#ollama-refresh");
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    ollamaStatus.textContent = t("Looking for Ollama models…");
    const current = dirty.has("ollama_model") ? modelSelect.value : view && view.ollama_model;
    try {
      const r = await fetch("/api/settings/ollama-models");
      const data = await r.json();
      if (!data.reachable) {
        setModelOptions([], current);
        ollamaStatus.textContent = t("Ollama isn't running — start it, then refresh");
      } else {
        setModelOptions(data.models, current);
        ollamaStatus.textContent = data.models.length
          ? t(data.models.length === 1 ? "{n} model installed." : "{n} models installed.", { n: data.models.length })
          : t("Ollama is running but has no models (ollama pull qwen3:8b).");
      }
    } catch (e) {
      ollamaStatus.textContent = t("Ollama isn't running — start it, then refresh");
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
    }
  }

  function busy(btn, on, text) {
    btn.disabled = on;
    if (on) {
      btn.dataset.label = btn.textContent;
      btn.textContent = text;
      btn.setAttribute("aria-busy", "true");
    } else {
      btn.textContent = btn.dataset.label || btn.textContent;
      btn.removeAttribute("aria-busy");
      // disabling the focused button dropped focus to <body>: give it back
      if (btn.isConnected && !drawer.hidden && (document.activeElement === document.body || !document.activeElement)) btn.focus();
    }
  }

  function validUrl(v) {
    return !v || /^https?:\/\//i.test(v);
  }

  async function postSettings(body) {
    const r = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (r.status === 422) {
      const data = await r.json().catch(() => ({}));
      for (const d of data.detail || []) {
        const field = (d.loc || [])[1];
        if (FIELDS.includes(field)) fieldError(field, String(d.msg || t("Invalid value")).replace(/^Value error, /, ""));
      }
      throw new Error("invalid");
    }
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }

  function collect() {
    const body = {};
    for (const field of dirty) {
      if (field === "translator") {
        const r = drawer.querySelector('input[name="translator"]:checked');
        if (r) body.translator = r.value;
      } else {
        const input = $("#s-" + field);
        const value = input.value.trim();
        if (field.endsWith("_api_key") && !value) continue; // empty key field: keep the saved one
        body[field] = value;
      }
    }
    return body;
  }

  form.addEventListener("input", (e) => {
    const name = e.target.name;
    if (FIELDS.includes(name)) dirty.add(name);
    const err = $("#s-" + name + "-err");
    if (err) err.textContent = "";
    e.target.removeAttribute("aria-invalid");
  });
  form.addEventListener("change", (e) => {
    if (FIELDS.includes(e.target.name)) dirty.add(e.target.name);
    if (e.target.name === "translator") showFor(e.target.value);
    if (e.target.name === "local_base_url") refreshLocal();
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearErrors();
    let bad = false;
    for (const field of ["ollama_host", "local_base_url", "openai_base_url"]) {
      if (!validUrl($("#s-" + field).value.trim())) {
        fieldError(field, t("Must start with http:// or https://"));
        if (field === "ollama_host") drawer.querySelector(".advanced").open = true;
        bad = true;
      }
    }
    if (bad) {
      setStatus(t("Fix the highlighted fields."), true);
      drawer.querySelector('[aria-invalid="true"]').focus();
      return;
    }
    const body = collect();
    if (!Object.keys(body).length) {
      setStatus(t("Nothing changed."));
      return;
    }
    busy(saveBtn, true, t("Saving…"));
    setStatus(t("Saving…"));
    try {
      render(await postSettings(body));
      setStatus(t("Saved. Now using {a}.", { a: view.active }));
    } catch (err) {
      setStatus(t(err.message === "invalid" ? "Fix the highlighted fields." : "Could not save settings."), true);
    } finally {
      busy(saveBtn, false);
    }
  });

  drawer.addEventListener("click", async (e) => {
    const btn = e.target.closest(".remove-key");
    if (btn) {
      busy(btn, true, t("Removing…"));
      let removed = false;
      try {
        render(await postSettings({ [btn.dataset.field]: null }));
        removed = true;
        setStatus(t("Key removed."));
      } catch (err) {
        setStatus(t("Could not remove the key."), true);
      } finally {
        busy(btn, false);
      }
      if (removed) $("#s-" + btn.dataset.field).focus();
      return;
    }
    if (e.target.closest("#ollama-refresh")) refreshModels();
    if (e.target.closest("#local-refresh")) refreshLocal();
    const preset = e.target.closest(".preset");
    if (preset) {
      const input = $("#s-local_base_url");
      input.value = preset.dataset.url;
      input.removeAttribute("aria-invalid");
      $("#s-local_base_url-err").textContent = "";
      dirty.add("local_base_url");
      refreshLocal();
    }
  });

  function chip(c) {
    const li = document.createElement("li");
    li.className = "chip chip-static";
    const ic = typeof channelIcon === "function" ? channelIcon(c.id) : null;
    if (ic) li.append(ic);
    li.append(document.createTextNode(t(c.id) + " · " + t(c.intensity)));
    return li;
  }

  testBtn.addEventListener("click", async () => {
    busy(testBtn, true, t("Testing…"));
    testResult.replaceChildren();
    const p = document.createElement("p");
    p.className = "small";
    p.textContent = t("Testing “here's some sugar water”…");
    testResult.append(p);
    try {
      const r = await fetch("/api/settings/test", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
      });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const res = await r.json();
      testResult.replaceChildren();
      const head = document.createElement("p");
      head.className = "small";
      head.textContent = t("“here's some sugar water” → translated by {s} in {t} s",
        { s: res.source || "?", t: Number(res.seconds).toFixed(2) });
      testResult.append(head);
      if (res.feelings && res.feelings.length) {
        testResult.append(feelingBars(res.feelings));
      } else if (res.channels && res.channels.length) {
        const ul = document.createElement("ul");
        ul.className = "chip-list";
        for (const c of res.channels) ul.append(chip(c));
        testResult.append(ul);
      } else {
        const none = document.createElement("p");
        none.className = "reason";
        none.textContent = t(res.unmapped || "no sensory channel");
        testResult.append(none);
      }
    } catch (err) {
      testResult.replaceChildren();
      const fail = document.createElement("p");
      fail.className = "form-error";
      fail.textContent = t("The test failed ({e}).", { e: err.message });
      testResult.append(fail);
    } finally {
      busy(testBtn, false);
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      testResult.scrollIntoView({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
    }
  });
})();
