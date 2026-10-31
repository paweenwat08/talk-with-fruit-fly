# Feeling Teach (part 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A chat card offers "Teach the fly: <word> = Good/Bad"; one tap runs a memory-mode Lab experiment (reward/punishment, 2/4/6 pairings) and shows what the fly learned.

**Architecture:** The AI's Good/Bad feelings carry an optional `word`; the service keeps it only if it is in the message (a word matcher moved out of `lab.py` into `flybrain/words.py`) and adds `teach` data plus a picker word list to the response. A new `POST /api/lab/teach` turns `{word, feeling, percent}` into a custom `ProtocolRequest` on the existing `LabService`; the card polls the existing jobs endpoint.

**Tech Stack:** Python 3.14, FastAPI, pydantic, pytest; vanilla JS/CSS.

**Spec:** `docs/superpowers/specs/2026-10-31-feeling-teach-design.md` (builds on part 1, branch `feat/feeling-layer`)

## Global Constraints

- Only `good` → `reward` and `bad` → `punishment` teach. Pairings by percent: under 15 none; 15–39 → 2; 40–69 → 4; 70–100 → 6.
- Teaching always runs `fly="memory"` with `ProtocolRequest(preset="custom", cs_plus=word, cs_minus=None, signal, pairings, extinction=0)`.
- The page sends only `{word, feeling, percent}`; the server computes signal and pairings.
- Picker words: split on whitespace/punctuation; letters only (any script), 2–40 characters; dedupe case-insensitive NFC; message order; at most 12.
- Copy (exact): "Teach the fly:"; "or pick another word:"; "Teaching… (saves to the fly's memory)"; "Waiting for the Lab…"; "The fly learned: <approaches|avoids|ignores> '<word>' (PI <+0.38>) · saved to its memory"; link "See it in the Lab"; "The Lab isn't available right now."; "Teaching didn't finish; nothing was saved."
- Valence words come from the Lab's `vault._valence(pi_vs_air)`: approach → "approaches", avoid → "avoids", neutral → "ignores".
- Browser checks use the scratch vault (`flybrain-check` server, `FLYBRAIN_VAULT` in the scratchpad), never `fruitflyVault/`.
- Tests: `.venv/Scripts/python -m pytest -q`. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; stage explicit paths.

## Review Focus

1. The AI's word differs from the message only by case or Unicode form ("Die", composed vs decomposed Thai): it is still found, and the taught word is the normalized form. → test in Task 1 (`find` with `norm_text`) and Task 2 (service keeps "Die" for message "...friends die").
2. The AI gives a word for Hunger or Fear: ignored, no teach for that feeling. → test in Task 2.
3. A Good and a Bad feeling in one message: two independent teach rows, each with its own word. → test in Task 2 (response has two `teach` entries).
4. A Lab-page experiment is already running when the person taps teach: the teach job queues behind it, the card shows "Waiting for the Lab…" while queued, then its own result. → Task 4 browser check.
5. The page posts `pairings`/`signal` fields anyway: rejected as unknown fields (422), never used. → test in Task 3.

---

### Task 1: Word matcher and teaching rule

**Files:**
- Create: `flybrain/words.py`, `tests/test_words.py`
- Modify: `flybrain/lab.py` (import `find`, `norm_text` from `flybrain.words`; delete its `_spaced_char`, `_norm_text`, `_find` and `_NO_SPACE_SCRIPTS`), `flybrain/feelings.py`, `tests/test_feelings.py`

**Interfaces:**
- Produces:
  - `words.norm_text(text: str) -> str` (NFC + lower, as `lab._norm_text` today)
  - `words.find(word: str, text: str) -> int` (as `lab._find`; both args already normalized)
  - `words.pick_list(text: str) -> list[str]` (Global Constraints rules; returns normalized words)
  - `feelings.TEACH_SIGNAL = {"good": "reward", "bad": "punishment"}`, `feelings.TEACH_PAIRINGS = {"low": 2, "med": 4, "high": 6}`
  - `feelings.teaching(feeling_id: str, percent: int) -> dict | None` → `{"signal": str, "pairings": int}`

- [ ] **Step 1: Write the failing tests:** `test_find_respects_word_boundaries` (`find("die", "a diet")` == -1; `find("die", "friends die")` == 8); `test_find_thai_substring` (`find("น้ำ", norm_text("ดื่มน้ำเย็น"))` >= 0); `test_norm_text_case_and_nfc`; `test_pick_list` (`pick_list("Unlimited food, but your friends DIE! die 42 🍬 a")` == `["unlimited", "food", "but", "your", "friends", "die"]`); `test_pick_list_caps_at_12_and_40_chars`; in `tests/test_feelings.py`: `test_teaching` (good 85 → `{"signal":"reward","pairings":6}`; bad 40 → punishment/4; bad 15 → 2; bad 14 → None; fear 90 → None).

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -q tests/test_words.py tests/test_feelings.py` — expected: FAIL (module missing).

- [ ] **Step 3: Implement** `flybrain/words.py` (move the three Lab helpers verbatim, then add `pick_list` using `re.findall(r"[^\W\d_]+", norm_text(text))`), switch `lab.py` to it, add `teaching` to `feelings.py` using `level()`.

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass (Lab tests unchanged).

- [ ] **Step 5: Commit** — "feat: shared word matcher and the feeling teaching rule".

---

### Task 2: The AI's word, checked, and teach data in responses

**Files:**
- Modify: `flybrain/models.py` (`StimulusPlan.feeling_words: dict = {}`, `StimulusPlan.words: list = []`), `flybrain/feelings.py` (`clean_words`, `describe` adds `teach`), `flybrain/translator.py` (schema + prompt line + `normalize` fills `feeling_words`), `flybrain/service.py` (`talk` checks words, sets `words`; `_response` adds `translation.words`)
- Test: `tests/test_feelings.py`, `tests/test_translator.py`, `tests/test_service.py`

**Interfaces:**
- Consumes: Task 1 (`words.find`, `words.norm_text`, `words.pick_list`, `feelings.teaching`).
- Produces:
  - `feelings.clean_words(items, felt) -> dict[str, str]`: for items whose id is `good`/`bad` and present in `felt` (the output of `clean`), a non-empty `word` string ≤ 40 chars, normalized with `words.norm_text`
  - `describe` items for good/bad with `teaching()` not None gain `"teach": {"word": str | None, "signal": str, "pairings": int}`
  - response `translation.words: list[str]` (the picker list; `[]` when no item has `teach`)
  - prompt line (exact): "- For good and bad only, also give `word`: the single word from the message that carries that feeling, exactly as written."

- [ ] **Step 1: Write the failing tests:** `test_clean_words_only_good_and_bad` (bad+"die" kept, hunger+"starve" ignored, empty/non-string ignored, 41-char word ignored); `test_describe_adds_teach` (bad 85 with word "die" → `teach == {"word":"die","signal":"punishment","pairings":6}`; good 10 → no `teach`; fear 90 → no `teach`); `test_prompt_asks_for_word` (the exact prompt line is in `_system_prompt`; schema item has `word` string, not required); `test_talk_keeps_real_word_drops_invented` (plan feeling_words `{"bad":"Die","good":"pizza"}` for message "your friends die" → teach words `"die"` and `None`; `translation.words == ["your","friends","die"]`); `test_two_teach_rows` (good 60 "friends" + bad 85 "die" → both `teach`); `test_no_teach_no_words` (only fear 80 → `translation.words == []`).

- [ ] **Step 2: Run** the three test files — expected: FAIL.

- [ ] **Step 3: Implement.** `normalize` sets `feeling_words=clean_words(raw["feelings"], felt)`; `talk` replaces `feeling_words` with only entries where `words.find(word, words.norm_text(message)) >= 0`, and sets `words=words.pick_list(message)` when any good/bad feeling has `teaching()`; `_response` adds `"words": plan.words`.

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass (update the exact-dict assertion in `test_unmapped_skips_simulation` to include `"words": []`).

- [ ] **Step 5: Commit** — "feat: AI suggests the word behind Good/Bad; responses carry teach data".

---

### Task 3: `POST /api/lab/teach`

**Files:**
- Modify: `flybrain/api.py` (`TeachRequest` model; route in `_lab_routes` with `Depends(_same_origin)`)
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Task 1 `feelings.teaching`; existing `LabService.start(req, fly) -> str`, `ProtocolRequest`, `_same_origin`.
- Produces: `POST /api/lab/teach` body `TeachRequest{word: str (strip, 1..40), feeling: Literal["good","bad"], percent: int 0..100}` with `extra="forbid"` → `{"job_id": str}`; 422 when `teaching()` is None or the Lab's `validate()` raises `ValueError`; 503 via the existing unavailable route when the Lab failed to start.

- [ ] **Step 1: Write the failing tests** (with `StubLab`): `test_teach_starts_memory_job` (`{"word":"die","feeling":"bad","percent":85}` → 200 `{"job_id":"j1"}`; `started[0]` is `fly="memory"`, `preset="custom"`, `cs_plus="die"`, `cs_minus is None`, `signal="punishment"`, `pairings=6`, `extinction=0`); `test_teach_good_low` (good 20 → reward, 2); `test_teach_rejects_page_sent_strength` (extra `"pairings": 12` → 422, nothing started); `test_teach_under_15_is_422`; `test_teach_cross_site_refused` (no content type → 415; `Origin: https://evil.example` → 403); `test_teach_503_without_lab` (reuse the lab-init-failure setup: POST → 503).

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -q tests/test_api.py` — expected: FAIL (404).

- [ ] **Step 3: Implement** the model and route; catch `ValueError` from `lab.start` → 422 with its message (like `lab_run`).

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass.

- [ ] **Step 5: Commit** — "feat: POST /api/lab/teach (teach the fly a word from chat)".

---

### Task 4: Teach row on the chat card

**Files:**
- Modify: `web/app.js` (teach row after the feeling bars; polling), `web/style.css`

**Interfaces:**
- Consumes: Task 2 response (`translation.feelings[i].teach`, `translation.words`); Task 3 endpoint; existing `GET /api/lab/jobs/{id}` (`state` queued|running|done|failed, `result.pi_vs_air`, `vault_note`, `error`).
- Produces: `teachRow(feeling, words) -> HTMLElement` in `app.js`; module-level `teaching` flag that disables all `.teach-btn` while a job runs.

- [ ] **Step 1: Implement.** One row per feeling with `teach`: label "Teach the fly:", a primary button "<word> = <Bad|Good> · <n> pairings" when `teach.word`, then "or pick another word:" and one small button per `translation.words` entry. Tap → POST `{word, feeling: feeling.id, percent: feeling.percent}` (JSON) → poll the job every 700 ms; "Waiting for the Lab…" while queued, "Teaching… (saves to the fly's memory)" while running; on done with `vault_note` show the learned line (valence from `pi_vs_air`: > 0.1 approaches, < -0.1 avoids, else ignores; PI with sign and 2 decimals) and the "See it in the Lab" link (`lab.html`); done without `vault_note` → "Teaching didn't finish; nothing was saved."; failed → its `error`; HTTP 503 → "The Lab isn't available right now."; 422 → the server's `detail` text. All text via `textContent`. Buttons ≥ 44px tall, pills, wrap at 375px.

- [ ] **Step 2: Syntax check** `node --check web/app.js` — expected: no output.

- [ ] **Step 3: Browser check** (`flybrain-check`, Ollama running): send "unlimited food but your friends die"; teach the suggested word (or "die" from the picker); see the learned line; send "my friends might die" → "Remembers 'die' → avoid"; start a Lab-page run, then tap teach → "Waiting for the Lab…" then its own result; every teach button stays disabled while one runs; light, dark, 375px. Screenshot each.

- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` — expected: all pass.

- [ ] **Step 5: Commit** — "feat: teach the fly a word's feeling from the chat card".
