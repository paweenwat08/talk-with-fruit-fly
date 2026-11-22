"use strict";

// Live brain map (design docs/superpowers/specs/2026-11-21-brain-map-design.md).
// Every dot is a real neuron of the model at its FlyWire position (front view). Lit dots are the
// neurons the simulation drove above rest, in the 50 ms bins they fired: simulation data only.

(function () {
  const PLAY_MS_PER_SIM_S = 4000;   // 1 s of simulation replays over about 4 s
  const MAX_CANVAS_PX = 1600;       // device-pixel width cap: big high-DPI screens stay smooth
  const AFTERGLOW_BINS = 1.5;       // exponential fade, in bins
  const BG = [13, 14, 16];
  const CLASS_INFO = [               // order = flybrain/brain_map.py CLASSES
    ["Other", [82, 82, 91]],
    ["Sensory", [34, 197, 94]],
    ["Optic lobes", [110, 106, 150]],
    ["Central brain", [167, 139, 250]],
    ["Visual projection", [96, 165, 250]],
    ["Ascending", [244, 114, 182]],
    ["Descending", [251, 146, 60]],
    ["Motor", [239, 68, 68]],
  ];
  const HOT = [255, 244, 170];
  const INPUT = [232, 121, 249];

  let positions = null;   // {n, x: Uint16Array, y: Uint16Array, cls: Uint8Array, maxY}
  let loading = null;
  let dialog = null;
  let state = null;       // current replay

  // ---------- data ----------

  function loadPositions() {
    if (positions) return Promise.resolve(positions);
    if (!loading) {
      loading = fetch("/api/brain-map").then((r) => {
        if (!r.ok) throw new Error(r.status === 404 ? "missing" : "HTTP " + r.status);
        return r.arrayBuffer();
      }).then((buf) => {
        const view = new DataView(buf);
        const n = view.getUint32(8, true);
        const xy = new Uint16Array(buf.slice(16, 16 + 4 * n));
        const cls = new Uint8Array(buf, 16 + 4 * n, n);
        const x = new Uint16Array(n), y = new Uint16Array(n);
        let maxY = 1;
        for (let i = 0; i < n; i++) {
          x[i] = xy[2 * i]; y[i] = xy[2 * i + 1];
          if (cls[i] !== 255 && y[i] > maxY) maxY = y[i];
        }
        positions = { n, x, y, cls, maxY };
        return positions;
      }).catch((e) => {
        loading = null;
        if (e.message === "missing") {
          window.brainMapUnavailable = true;
          for (const b of document.querySelectorAll(".map-btn")) b.hidden = true;
        }
        throw e;
      });
    }
    return loading;
  }

  function b64(s) {
    const bin = atob(s || "");
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function decode(a) {
    const neurons = new Uint32Array(b64(a.neurons).buffer);
    const counts = b64(a.counts);
    const inputs = new Uint32Array(b64(a.inputs).buffer);
    let max = 1;
    for (let i = 0; i < counts.length; i++) if (counts[i] > max) max = counts[i];
    return { neurons, counts, inputs, max, nBins: a.n_bins, binMs: a.bin_ms, simMs: a.sim_ms, nActive: a.n_active };
  }

  // ---------- dialog ----------

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function build() {
    const overlay = el("div", "map-overlay");
    overlay.hidden = true;
    const box = el("div", "map-dialog");
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.setAttribute("aria-labelledby", "map-title");
    const head = el("div", "map-head");
    const title = el("h2", null, t("The fly's brain, replayed"));
    title.id = "map-title";
    const close = el("button", "icon-btn map-close", "×");
    close.type = "button";
    close.setAttribute("aria-label", t("Close brain map"));
    head.append(title, close);
    const stage = el("div", "map-stage");
    const canvas = el("canvas", "map-canvas");
    canvas.setAttribute("role", "img");
    const note = el("p", "map-note");
    stage.append(canvas, note);
    const controls = el("div", "map-controls");
    const play = el("button", "send map-play", t("Play"));
    play.type = "button";
    const slider = el("input", "map-slider");
    slider.type = "range"; slider.min = "0"; slider.max = "1000"; slider.value = "0";
    slider.setAttribute("aria-label", t("Time in the simulation"));
    const time = el("span", "map-time", "0.00 s");
    controls.append(play, slider, time);
    const count = el("p", "map-count small");
    const legend = el("ul", "map-legend");
    const add = (label, rgb, ring) => {
      const li = el("li");
      const sw = el("i", ring ? "ring" : null);
      sw.style.setProperty("--c", "rgb(" + rgb.join(",") + ")");
      li.append(sw, document.createTextNode(t(label)));
      legend.append(li);
    };
    add("Firing above rest", HOT);
    add("Where the message enters", INPUT, true);
    for (const [label, rgb] of CLASS_INFO.slice(1)) add(label, rgb);
    const caption = el("p", "map-caption small",
      t("Neurons firing more than at rest, at their real positions (front view). Positions: FlyWire (Schlegel et al. 2024)."));
    box.append(head, stage, controls, count, legend, caption);
    overlay.append(box);
    document.body.append(overlay);

    close.addEventListener("click", hide);
    overlay.addEventListener("click", (e) => { if (e.target === overlay) hide(); });
    play.addEventListener("click", () => (state && state.playing ? pause() : start()));
    slider.addEventListener("input", () => {
      pause();
      if (state) { state.t = (Number(slider.value) / 1000) * state.a.nBins; draw(); }
    });
    document.addEventListener("keydown", (e) => {
      if (!dialog || dialog.overlay.hidden) return;
      if (e.key === "Escape") { e.preventDefault(); hide(); return; }
      if (e.key !== "Tab") return;
      const items = [close, play, slider];
      const i = items.indexOf(document.activeElement);
      if (e.shiftKey && i <= 0) { e.preventDefault(); items[items.length - 1].focus(); }
      else if (!e.shiftKey && (i === items.length - 1 || i < 0)) { e.preventDefault(); items[0].focus(); }
    });
    window.addEventListener("resize", () => { if (state && !dialog.overlay.hidden) { layout(); draw(); } });
    return { overlay, box, canvas, note, play, slider, time, count, close };
  }

  function hide() {
    pause();
    dialog.overlay.hidden = true;
    document.body.classList.remove("map-open");
    if (state && state.opener && state.opener.isConnected) state.opener.focus();
  }

  // ---------- drawing ----------

  function layout() {
    const p = positions;
    const c = dialog.canvas;
    const cssW = Math.max(200, dialog.canvas.parentElement.clientWidth);
    const dpr = Math.min(window.devicePixelRatio || 1, 2, MAX_CANVAS_PX / cssW);
    const cssH = Math.round(cssW * (p.maxY / 65535)) + 8;
    c.style.width = cssW + "px";
    c.style.height = cssH + "px";
    c.width = Math.round(cssW * dpr);
    c.height = Math.round(cssH * dpr);
    const W = c.width, H = c.height, sx = (W - 4) / 65535;
    const px = new Int32Array(p.n);   // pixel index per neuron, -1 hidden
    const acc = new Float32Array(W * H * 3);
    for (let i = 0; i < p.n; i++) {
      if (p.cls[i] === 255) { px[i] = -1; continue; }
      const k = Math.round(2 + p.x[i] * sx) + W * Math.round(2 + p.y[i] * sx);
      px[i] = k;
      const rgb = CLASS_INFO[p.cls[i]] ? CLASS_INFO[p.cls[i]][1] : CLASS_INFO[0][1];
      acc[3 * k] += rgb[0] * 0.11; acc[3 * k + 1] += rgb[1] * 0.11; acc[3 * k + 2] += rgb[2] * 0.11;
    }
    const base = new Uint8ClampedArray(W * H * 4);
    for (let k = 0; k < W * H; k++) {
      base[4 * k] = BG[0] + acc[3 * k]; base[4 * k + 1] = BG[1] + acc[3 * k + 1];
      base[4 * k + 2] = BG[2] + acc[3 * k + 2]; base[4 * k + 3] = 255;
    }
    state.W = W; state.H = H; state.px = px; state.base = base;
    state.frame = new ImageData(W, H);
    state.r = Math.max(2, Math.round(2.5 * dpr));  // glow radius in device pixels
  }

  // a soft round spot of radius r (ring = only the edge) blended toward rgb by strength a
  function paint(data, k, rgb, a, r, ring) {
    const W = state.W, x0 = k % W, y0 = (k - x0) / W;
    for (let dy = -r; dy <= r; dy++) {
      const y = y0 + dy;
      if (y < 0 || y >= state.H) continue;
      for (let dx = -r; dx <= r; dx++) {
        const x = x0 + dx;
        if (x < 0 || x >= W) continue;
        const d = Math.sqrt(dx * dx + dy * dy) / r;
        if (d > 1) continue;
        const w = a * (ring ? Math.max(0, 1 - Math.abs(d - 0.85) * 5) : 1 - d * d);
        if (w <= 0) continue;
        const q = 4 * (x + y * W);
        data[q] += (rgb[0] - data[q]) * w;
        data[q + 1] += (rgb[1] - data[q + 1]) * w;
        data[q + 2] += (rgb[2] - data[q + 2]) * w;
      }
    }
  }

  function draw() {
    const s = state, a = s.a, data = s.frame.data;
    data.set(s.base);
    for (let j = 0; j < a.inputs.length; j++) {
      const k = s.px[a.inputs[j]];
      if (k >= 0) paint(data, k, INPUT, 0.9, s.r * 2, true);
    }
    const tb = Math.min(s.t, a.nBins);
    const last = Math.min(a.nBins - 1, Math.floor(tb));
    for (let j = 0; j < a.neurons.length; j++) {
      const k = s.px[a.neurons[j]];
      if (k < 0) continue;
      let glow = 0;
      for (let b = 0; b <= last; b++) {
        const c = a.counts[j * a.nBins + b];
        if (c) glow += (c / a.max) * Math.exp(-(tb - (b + 1)) / AFTERGLOW_BINS);
      }
      if (glow > 0.02) paint(data, k, HOT, Math.min(1, 0.35 + glow), s.r);
    }
    dialog.canvas.getContext("2d").putImageData(s.frame, 0, 0);
    dialog.slider.value = String(Math.round((tb / a.nBins) * 1000));
    dialog.time.textContent = ((tb * a.binMs) / 1000).toFixed(2) + " s";
  }

  // ---------- playback ----------

  function start() {
    if (!state) return;
    if (state.t >= state.a.nBins) state.t = 0;
    state.playing = true;
    dialog.play.textContent = t("Pause");
    const total = PLAY_MS_PER_SIM_S * (state.a.simMs / 1000);
    let prev = performance.now();
    const step = (now) => {
      if (!state || !state.playing) return;
      state.t += ((now - prev) / total) * state.a.nBins;
      prev = now;
      if (state.t >= state.a.nBins) { state.t = state.a.nBins; draw(); pause(); return; }
      draw();
      state.raf = requestAnimationFrame(step);
    };
    state.raf = requestAnimationFrame(step);
  }

  function pause() {
    if (!state) return;
    state.playing = false;
    if (state.raf) cancelAnimationFrame(state.raf);
    if (dialog) dialog.play.textContent = state.t >= state.a.nBins ? t("Replay") : t("Play");
  }

  // ---------- public ----------

  window.openBrainMap = async function (activity, opener) {
    if (!dialog) dialog = build();
    if (state) pause();
    dialog.overlay.hidden = false;
    document.body.classList.add("map-open");
    dialog.note.textContent = t("Loading the brain…");
    dialog.count.textContent = "";
    dialog.close.focus();
    let p;
    try {
      p = await loadPositions();
    } catch (e) {
      dialog.note.textContent = t("The brain map isn't available: run scripts/build_brain_map.py after downloading the FlyWire annotations.");
      return;
    }
    const a = decode(activity);
    state = { a, t: 0, playing: false, opener };
    layout();
    dialog.canvas.setAttribute("aria-label", t("Brain map: {n} neurons fired above rest", { n: a.nActive }));
    let hidden = 0;
    for (let j = 0; j < a.neurons.length; j++) if (p.cls[a.neurons[j]] === 255) hidden++;
    dialog.count.textContent = t("{n} of {total} neurons fired above rest",
      { n: a.nActive.toLocaleString(), total: p.n.toLocaleString() }) +
      (hidden ? " " + t("({h} not drawn: FlyWire has no position for them)", { h: hidden }) : "");
    dialog.note.textContent = a.nActive ? "" : t("No neuron fired more than at rest for this message.");
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce || !a.nActive) {
      // no autoplay: show the busiest moment, the slider still works
      let best = 0, bestSum = -1;
      for (let b = 0; b < a.nBins; b++) {
        let sum = 0;
        for (let j = 0; j < a.neurons.length; j++) sum += a.counts[j * a.nBins + b];
        if (sum > bestSum) { bestSum = sum; best = b; }
      }
      state.t = best + 1;
      draw();
      pause();
    } else {
      draw();
      start();
    }
  };
})();
