# Feeling Layer (part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Translators turn a message into named feelings with a percent; a fixed table turns feelings into fly senses; result cards show one bar per feeling (layout A).

**Architecture:** A new pure unit `flybrain/feelings.py` owns the feeling list, validation, the percent→level rule and the response description. The shared Claude/LLM validation in `flybrain/translator.py` switches from channels to feelings, so all AI backends change at once; `StimulusPlan.channels` keeps its shape and is derived, so the brain, cache and readouts are untouched. Keywords and chips also attach feelings. The web shows bars from a shared `web/feelings.js`.

**Tech Stack:** Python 3.14, FastAPI, pydantic, PyYAML, pytest; vanilla JS/CSS.

**Spec:** `docs/superpowers/specs/2026-10-31-feeling-layer-design.md`

## Global Constraints

- Feelings (id → label, channel): `sweet` Sweet craving → `sugar`; `thirst` Thirst → `water`; `disgust` Disgust → `bitter`; `fear` Fear → `looming`; `touch` Touch → `antenna_touch`; `good` Good → none; `bad` Bad → none; `hunger` Hunger → none. Meanings verbatim from the spec table.
- Percent → level: `< 15` not sent; 15–39 `low`; 40–69 `med`; 70–100 `high`.
- Keywords: fixed 50 percent. Chips: representative percent of their level: low 25, med 55, high 85.
- Can't-feel text on the card: "the fly can't feel this yet". Feelings-only card line: "Your words had feelings, but none a fly can feel yet, so nothing was sent to its brain."
- No dopamine, Lab, Thai labels or user-editable feelings (part 2 / out of scope).
- Tests run with `.venv/Scripts/python -m pytest -q` (default suite, `FLYBRAIN_VAULT` untouched). Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; stage explicit paths only.

## Review Focus

1. The AI returns `percent` as a string (`"72"`) or a float (`72.6`): floats are rounded to an int; strings and booleans make that feeling invalid (dropped). → test in Task 1.
2. Every feeling found is under 15% or can't-feel-yet: nothing is simulated, and the card shows the bars plus the feelings-only line, never "The fly can't sense that." → tests in Task 3 (service) and Task 4 (browser check).
3. A channel's `min_intensity` floor raises what is sent (e.g. Fear 20% → `low`, floor `high`): the bar's `sends` text shows the level actually sent, not the level the percent implied. → test in Task 3.
4. The settings "Test translator" result on the **Lab page** (which has no `app.js`) shows the bars too. → Task 4 browser check.
5. An AI reply with valid structure but only unknown feelings and no `unmapped` is asked once more, then becomes "no sensory channel". → test in Task 2.

---

### Task 1: Feelings unit, config and model

**Files:**
- Create: `config/feelings.yaml`, `flybrain/feelings.py`, `tests/test_feelings.py`
- Modify: `flybrain/models.py` (new `Feeling`; `Config.feelings`; `StimulusPlan.feelings`), `tests/conftest.py` (helper)

**Interfaces:**
- Produces:
  - `models.Feeling(id: str, label: str, meaning: str, channel: str | None)` (dataclass)
  - `Config.feelings: dict[str, Feeling]` (default `{}`), `StimulusPlan.feelings: list[tuple[str, int]]` (default `[]`, sorted by percent descending)
  - `feelings.MIN_SENT = 15`, `feelings.KEYWORD_PERCENT = 50`, `feelings.CHIP_PERCENT = {"low": 25, "med": 55, "high": 85}`
  - `feelings.load_feelings(path, channel_ids) -> dict[str, Feeling]` (raises `ValueError` on an unknown channel id or duplicate id)
  - `feelings.clean(items, config) -> list[tuple[str, int]]`: items are dicts `{"id", "percent"}`; keeps known ids with int/float percent (rounded, clamped 0–100), merges duplicates keeping the higher, sorts by percent descending
  - `feelings.level(percent: int) -> str | None` (`None` under `MIN_SENT`)
  - `feelings.to_channels(feelings, config) -> list[tuple[str, str]]` (one per channel, the stronger feeling wins)
  - `feelings.for_channel(config, channel_id) -> str | None` (the feeling id whose channel is this one)
  - `feelings.describe(plan, config) -> list[dict]`: `{"id", "label", "percent", "sends"}`, `sends` = `"<channel> · <level actually in plan.channels>"`, `"not sent (under 15%)"`, or `None` for can't-feel-yet
  - `tests/conftest.py`: `with_feelings(config) -> Config` adds the standard feelings whose channel exists in `config` (plus good/bad/hunger)

- [ ] **Step 1: Write the failing tests** in `tests/test_feelings.py`:
  `test_level_boundaries` (14→None, 15→"low", 39→"low", 40→"med", 69→"med", 70→"high", 100→"high");
  `test_clean_drops_unknown_and_merges` (`[{"id":"fear","percent":40},{"id":"fear","percent":72},{"id":"lonely","percent":90}]` → `[("fear",72)]`);
  `test_clean_clamps_and_rounds` (150→100, -5→0, 72.6→73);
  `test_clean_rejects_non_numbers` (`"72"`, `True`, missing → dropped);
  `test_to_channels` (fear 72, disgust 40, bad 85, sweet 10 → `[("looming","high"),("bitter","med")]`);
  `test_load_real_file` (`config/feelings.yaml` loads all 8 with the Global Constraints channels);
  `test_load_unknown_channel_fails` (tmp YAML with `channel: smell` → `ValueError`);
  `test_describe_sends_actual_level` (plan with feelings `[("fear",20)]` and channels `[("looming","high")]` → `sends == "looming · high"`; `("bad",85)` → `None`; `("sweet",10)` → `"not sent (under 15%)"`).

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -q tests/test_feelings.py` — expected: FAIL (module missing).

- [ ] **Step 3: Implement** `config/feelings.yaml` (top-level `feelings:` list of `{id, label, meaning, channel}`, meanings verbatim from the spec), the model additions, `flybrain/feelings.py` with the Interfaces above (PyYAML like `channels.py`), and `with_feelings` in `tests/conftest.py`.

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass (existing tests untouched by default fields).

- [ ] **Step 5: Commit** `config/feelings.yaml flybrain/feelings.py flybrain/models.py tests/test_feelings.py tests/conftest.py` — "feat: feelings unit (fixed list, percent levels, mapping to senses)".

---

### Task 2: AI translators return feelings

**Files:**
- Modify: `flybrain/translator.py` (`_system_prompt`, `_tool`, `_valid`, `normalize`), `flybrain/translators/_llm.py` (pass config to `_valid`), `flybrain/translators/__init__.py` (docstring)
- Test: `tests/test_translator.py`, `tests/test_ollama_translator.py`, `tests/test_openai_translator.py`, `tests/test_local_app.py`, `tests/test_translator_select.py`, `tests/test_api_settings.py` (fake replies and fixtures move to feelings via `with_feelings`)

**Interfaces:**
- Consumes: Task 1 (`Config.feelings`, `feelings.clean`, `feelings.to_channels`).
- Produces:
  - Tool / JSON schema: `{"feelings": [{"id": enum(config.feelings), "percent": integer 0..100}], "unmapped": string|null}`, `required: ["feelings"]`
  - `translator._valid(raw, config) -> bool`: structure is right AND (`feelings.clean(...)` is non-empty OR `unmapped` is a non-empty string)
  - `translator.normalize(raw, config) -> StimulusPlan` with `feelings=clean(...)`, `channels=to_channels(...)`, and `unmapped` = the reply's reason (or `NO_CHANNEL`) only when there are no feelings at all

- [ ] **Step 1: Write the failing tests:** in `tests/test_translator.py`: `test_prompt_lists_feelings_with_meanings` (every feeling label and meaning appears; no channel ids are offered as choices); `test_normalize_feelings_to_channels` (reply fear 72 + bad 85 → `plan.feelings == [("bad",85),("fear",72)]`, `plan.channels == [("looming","high")]`, `unmapped is None`); `test_only_unknown_feelings_retries_then_no_channel` (fake client returns `{"feelings":[{"id":"guilt","percent":80}]}` twice → `unmapped == NO_CHANNEL`, two calls). Update the existing fake replies in the five test files listed above from `channels` to `feelings` (e.g. `{"id":"sugar","intensity":"low"}` → `{"id":"sweet","percent":30}`), keeping each test's intent.

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -q tests/test_translator.py` — expected: FAIL.

- [ ] **Step 3: Implement** the four functions. Prompt: list `- <id> (<label>): <meaning>` per feeling; rules: pick only listed feelings, give each a percent 0–100 for how strongly the message expresses it, omit absent ones; if none apply, return no feelings and a short `unmapped` reason. Keep the last line "- Respond only by calling the report_stimuli tool." (`_llm.json_prompt` relies on it).

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass.

- [ ] **Step 5: Commit** the modified source and test files — "feat: AI translators report feelings; senses follow the fixed table".

---

### Task 3: Keywords, chips and responses carry feelings

**Files:**
- Modify: `flybrain/translators/keyword.py`, `flybrain/service.py` (`stimulate`, `_response`, `_run`), `flybrain/api.py` (load `config/feelings.yaml` in `_load_services`; `feelings` in `/api/settings/test`), `README.md` (one paragraph on feelings)
- Test: `tests/test_keyword_translator.py`, `tests/test_service.py`, `tests/test_api.py`, `tests/test_api_settings.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - Keyword plans: `feelings = [(for_channel(config, cid), KEYWORD_PERCENT) ...]` for every channel hit (channels without a feeling keep working, just no bar); `keyword.translate` sets `source = "keywords (fixed strength)"`; `keyword.SOURCE` stays `"keywords"`, so the settings label and the fallback label `keywords (fallback: …)` are unchanged
  - `FlyService.stimulate`: plan feelings `[(for_channel(config, cid), CHIP_PERCENT[intensity])]`
  - Every response's `translation` gains `"feelings": feelings.describe(plan_after_floors, config)`; `/api/settings/test` returns `"feelings"` too
  - `api.FEELINGS_YAML = PROJECT_ROOT / "config" / "feelings.yaml"`; `_load_services` sets `config.feelings = load_feelings(FEELINGS_YAML, config.channels)`

- [ ] **Step 1: Write the failing tests:** `test_keywords_produce_fixed_feelings` ("sugar water" → feelings sweet 50 and thirst 50, channels sugar/water `med`); `test_chip_feeling_matches_level` (stimulate looming `high` → feelings `[("fear",85)]`, response `sends == "looming · high"`); `test_floor_shows_level_actually_sent` (a channel with `min_intensity: high`, feeling 20 → `sends` says `high`); `test_feelings_only_skips_simulation` (translator returns only bad 85 + sweet 10 → `reading is None`, no simulate call, `translation.feelings` has both, `unmapped is None`); `test_settings_test_endpoint_includes_feelings`.

- [ ] **Step 2: Run** the four test files — expected: FAIL.

- [ ] **Step 3: Implement.** In `_run`, describe the plan after `apply_floors` so `sends` reflects floors (the plan passed to `_response` must be the floored one).

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass.

- [ ] **Step 5: Commit** — "feat: keywords and chips report feelings; responses include feeling bars data".

---

### Task 4: Feeling bars on the card (layout A)

**Files:**
- Create: `web/feelings.js`
- Modify: `web/app.js` (`renderBody`: bars replace the sense-chip row; feelings-only card), `web/settings.js` (Test result shows bars), `web/style.css`, `web/index.html` and `web/lab.html` (load `feelings.js` before `app.js` / `lab.js`)

**Interfaces:**
- Consumes: Task 3 response field `translation.feelings` (`[{id, label, percent, sends}]`).
- Produces: global `feelingBars(list) -> HTMLElement`: a `div.feelings` with a label "Feelings in your words" and one `div.feeling` per item sorted as given: name, `div.feeling-bar > i` (width = percent%), `span.feeling-pct` ("72%"), and `p.feeling-sends` = `"→ " + sends`, or `"→ the fly can't feel this yet"` with class `feeling-off` when `sends` is null. Text via `textContent` only.

- [ ] **Step 1: Implement** `feelingBars` and use it: in `renderBody` after the plain-words line, keep `translation-label` (source) above the bars, drop the `chip-list` of senses; when `reading` is null and `feelings.length`, render a card with the specimen, the bars and the Global Constraints feelings-only line instead of "The fly can't sense that."; settings Test result renders `feelingBars(res.feelings)` instead of chips. Style: bar track `var(--surface-2)`, fill `var(--accent)`, off rows `var(--faint)` text and `var(--none)` fill, monospace for `%` and `sends`, rows ≥ 24px tall; works at 375px.

- [ ] **Step 2: Syntax check** `node --check web/feelings.js web/app.js web/settings.js` — expected: no output.

- [ ] **Step 3: Browser check** with the scratch-settings server (`flybrain-check`, port 8765): send "unlimited food but your friends die" (Ollama), a chip (Looming shadow → Fear 85% → looming · high), a keywords message ("sugar water"), and a feelings-only message ("I feel sad and hungry" → bars greyed, feelings-only line, no fly reading); settings Test on both pages shows bars; light and dark; 375px no horizontal scroll. Screenshot each.

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass.

- [ ] **Step 5: Commit** — "feat: feeling bars on result cards (layout A)".
