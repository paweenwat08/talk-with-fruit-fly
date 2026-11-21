"use strict";

// Feeling bars (chat cards and the settings Test result, on both pages).
// list: [{id, label, percent, sends}] from the server; sends is "looming · high",
// "not sent (under 15%)", or null when a fly can't feel this yet. Text is set with textContent only.

function feelingBars(list) {
  const box = document.createElement("div");
  box.className = "feelings";
  const head = document.createElement("p");
  head.className = "feelings-label";
  head.textContent = t("Feelings in your words");
  box.append(head);
  for (const f of list || []) {
    const pct = Math.max(0, Math.min(100, Number(f.percent) || 0));
    const row = document.createElement("div");
    row.className = "feeling" + (f.sends ? "" : " feeling-off");
    const name = document.createElement("span");
    name.className = "feeling-name";
    name.textContent = t(f.label || f.id);
    const bar = document.createElement("span");
    bar.className = "feeling-bar";
    bar.setAttribute("aria-hidden", "true");
    const fill = document.createElement("i");
    fill.style.width = pct + "%";
    bar.append(fill);
    const num = document.createElement("span");
    num.className = "feeling-pct";
    num.textContent = pct + "%";
    const sends = document.createElement("p");
    sends.className = "feeling-sends";
    sends.textContent = "→ " + (tSends(f.sends) || t("the fly can't feel this yet"));
    row.append(name, bar, num, sends);
    box.append(row);
  }
  return box;
}
