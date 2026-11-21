# Train the Fly to Answer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The person trains the fly (Lab rate model) to pick one answer word per cue word, and chat shows the brain's chosen answer when a message contains a trained cue.

**Architecture:** Pure logic in `flybrain/answers.py` (validate, train, answer by N-way fly vote), storage in `flybrain/answer_store.py` (vault folder `Answers/`), wiring in `LabService` and `api.py`, UI in a new Lab panel (`web/answers.js`) and an answer block on chat cards.

**Tech Stack:** Python 3 / FastAPI / numpy (existing), vanilla JS, pytest.

**Spec:** `docs/superpowers/specs/2026-11-21-train-to-answer-design.md`

## Global Constraints

- Up to **10** questions; each has 1 cue, 1 right answer, **1–3** wrong answers (2–4 options).
- Words use the Lab rule `flybrain.odor.normalize_word` (1–30 chars after normalising).
- Training: **4** epochs, every (cue, option) pair once per epoch in shuffled order, reward = PAM rows at `dan_rate_hz`, punishment = PPL1 rows; always starts from an empty answer memory (`np.ones(len(mcfg.syn_pos))`).
- Answering uses base weights + the answer memory only (learned words NOT applied), `test_trials` flies, MBON background as in the T-maze, N-way softmax with `mcfg.params["beta"]`.
- Every simulation goes through `FlyService.run_exclusive` (`LabService._simulate`); training runs under the Lab lock.
- Answer memory lives only in `<vault>/Answers/` (never `Memory/`); "Reset fly" archives it.
- A failed training job leaves the saved answer memory unchanged.
- Sense chips (`/api/stimulate`) never produce an answer; Lab unavailable → `answer: null`.
- Every new on-screen string has a Thai entry in `web/i18n.js`; script/style links bump to `?v=3`.
- Tests never touch the real vault (`FLYBRAIN_VAULT` / `tmp_path`).
- No wording claiming the fly understands; the UI says it memorises pairs.

## Review Focus

1. Chat text differs in case or punctuation from the cue ("Hungry?" with cue `hungry`; "หิวข้าวมั้ย" with cue `หิว`) → still answers. (Task 4 test.)
2. The person deletes or breaks `Answers/answers.npz` in Obsidian → no answer, a warning in the memory panel, no 500. (Task 2 + Task 4 tests.)
3. Chat asks while a training job is running → answers from the previous saved memory; after the job saves, the next chat uses the new one (cache invalidated). (Task 4 test.)
4. "Reset fly" → `Answers/` moved to the archive and chat stops answering. (Task 4 test.)
5. Duplicates that only appear after normalising ("กิน" and " กิน!" as two options; cue "Hungry" vs "hungry") → rejected with a clear message, not trained. (Task 1 test.)

---

### Task 1: Answer logic (validate, train, answer, self-test)

**Files:**
- Create: `flybrain/answers.py`
- Test: `tests/test_answers.py` (uses `toy()` and `Stub` from `tests/test_protocol.py`)

**Interfaces:**
- Produces:
  - `MAX_ITEMS = 10`, `EPOCHS = 4`
  - `@dataclass(frozen=True) class AnswerItem: cue: str; answer: str; wrong: tuple[str, ...]` with property `options -> tuple[str, ...]` = `(answer, *wrong)`
  - `parse_items(raw: list[dict]) -> list[AnswerItem]` — dicts `{"cue", "answer", "wrong": [...]}`; normalises every word; raises `ValueError` with a person-readable message.
  - `total_trials(items) -> int` = `EPOCHS * sum(len(i.options) for i in items)`
  - `train_answers(items, base, mcfg, simulate_fn, settings, on_trial=None) -> np.ndarray` (factors); `on_trial(dict(i, cue, option, signal))` after each trial.
  - `answer(cue: str, options: tuple, base, mcfg, factors, simulate_fn, settings) -> dict` = `{"cue", "winner", "counts": {option: int}, "n": int}`
  - `self_test(items, base, mcfg, factors, simulate_fn, settings) -> dict` = `{"items": [{"cue","answer","wrong","winner","counts","n","correct": bool}], "score": {"correct": int, "total": int}}`

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_normalises_and_builds_options():
    [it] = parse_items([{"cue": " Hungry? ", "answer": "Eat", "wrong": ["sleep", "fly"]}])
    assert it == AnswerItem("hungry", "eat", ("sleep", "fly")) and it.options == ("eat", "sleep", "fly")

@pytest.mark.parametrize("raw,msg", [
    ([], "at least 1"),
    ([{"cue": f"c{i}", "answer": "a", "wrong": ["b"]} for i in range(11)], "at most 10"),
    ([{"cue": "c", "answer": "a", "wrong": []}], "1 to 3 wrong"),
    ([{"cue": "c", "answer": "a", "wrong": ["b", "c2", "d", "e"]}], "1 to 3 wrong"),
    ([{"cue": "c", "answer": "กิน", "wrong": [" กิน!"]}], "different"),
    ([{"cue": "c", "answer": "c", "wrong": ["b"]}], "cue"),
    ([{"cue": "Hungry", "answer": "a", "wrong": ["b"]}, {"cue": "hungry", "answer": "x", "wrong": ["y"]}], "twice"),
    ([{"cue": "!!", "answer": "a", "wrong": ["b"]}], "word"),
])
def test_parse_rejects(raw, msg):
    with pytest.raises(ValueError, match=msg):
        parse_items(raw)

def test_train_runs_every_pair_each_epoch_with_right_signal():
    # 2 items x 2 options x 4 epochs = 16 trials; right option -> PAM row driven, wrong -> PPL1 row driven
    ...  # record via on_trial and Stub.inputs; assert len == total_trials(items) == 16,
         # assert each (cue, option) appears EPOCHS times, PAM in inputs iff option == answer

def test_train_starts_from_ones_and_is_reproducible():
    # same seed -> identical factors; factors differ from np.ones (learning happened on the toy)

def test_answer_counts_sum_to_test_trials_and_winner_is_max():
    # counts keys == options, sum == mcfg.params["test_trials"], winner == argmax (ties -> first option)

def test_answer_is_deterministic_for_same_cue_and_memory():
    # two calls, same inputs -> identical dict

def test_self_test_scores_items():
    # score.total == len(items); correct == number of items whose winner == answer
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_answers.py -v`
Expected: FAIL (`ModuleNotFoundError: flybrain.answers`).

- [ ] **Step 3: Implement `flybrain/answers.py`**

Reuse `protocol._merge`, `protocol.background`, `protocol._derive`, `odor.odor_inputs`, `plasticity.learn`, `memory.effective_weights` with `WordMemory("<answers>", factors, 1.0)`, `tmaze.drive`. Training trial `k` uses `dataclasses.replace(settings, trials=1, sim_ms=trial_ms, seed=settings.seed + k)`; shuffle with `np.random.default_rng(settings.seed)`. Answer arm per option: `trials=test_trials`, `seed=_derive(settings.seed, "answer-arm", cue, option)`; inputs `_merge(background, odor_inputs(cue), odor_inputs(option))`. N-way vote:

```python
D = np.stack([drive[o] for o in options])            # (n_options, n_flies)
x = beta * (D - D.max(axis=0))                        # stable softmax per fly
p = np.exp(x) / np.exp(x).sum(axis=0)
rng = np.random.default_rng(_derive(settings.seed, "answer-choice", cue, *options))
picks = [rng.choice(len(options), p=p[:, i]) for i in range(D.shape[1])]
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_answers.py -v` — Expected: all PASS.

- [ ] **Step 5: Commit** — `git add flybrain/answers.py tests/test_answers.py && git commit -m "feat: answer training logic (cue + option pairs, N-way fly vote)"`

---

### Task 2: Answer storage in the vault

**Files:**
- Create: `flybrain/answer_store.py`
- Modify: `flybrain/vault.py` (`reset()`: add `"Answers"` to the moved names)
- Test: `tests/test_answer_store.py`

**Interfaces:**
- Consumes: `AnswerItem`, `self_test` result dict (Task 1).
- Produces:
  - `save(root: Path, items, factors: np.ndarray, result: dict) -> Path` — writes `Answers/answers.npz` (`factors`, `meta` = JSON string of items, result, `trained` ISO date) and `Answers/Answers.md`; atomic (reuse `vault._atomic` / `vault._atomic_text`). Returns the `.md` path.
  - `load(root: Path, n_syn: int) -> dict | None` — `{"items": [AnswerItem], "factors": ndarray, "result": dict, "trained": str}`; `None` if the folder or npz is missing.
  - `class AnswerStoreError(Exception)` raised by `load` for a corrupt/unreadable npz or a factors length other than `n_syn` (callers pass `len(mcfg.syn_pos)`).

- [ ] **Step 1: Write the failing tests**

```python
def test_save_then_load_round_trips(tmp_path): ...       # items, factors (np.allclose), result, trained
def test_markdown_lists_every_cue_and_score(tmp_path): ...  # "| หิว | กิน |" row, "2 of 3 right"
def test_load_missing_returns_none(tmp_path): assert load(tmp_path, 4) is None
def test_load_corrupt_raises(tmp_path): ...              # write b"junk" to Answers/answers.npz -> AnswerStoreError
def test_load_wrong_length_raises(tmp_path): ...         # saved with 4 factors, load(n_syn=5) -> AnswerStoreError
def test_reset_archives_answers(tmp_path): ...           # Vault(tmp, toy mcfg).reset() moves Answers/ into the archive dir
```

- [ ] **Step 2: Run to verify they fail** — `.venv/Scripts/python -m pytest tests/test_answer_store.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement `answer_store.py` and the one-line `reset()` change.** `Answers.md` front matter `type: answers`, then a table `| cue | answer | wrong | fly's answer | votes |` and a line `{correct} of {total} right · trained {date}` plus the honest note "The fly memorises these pairs; it doesn't understand them."
- [ ] **Step 4: Run to verify they pass**, plus `tests/test_vault.py` still passes.
- [ ] **Step 5: Commit** — `feat: store trained answers in the vault (Answers/)`

---

### Task 3: LabService — training job, summary, chat lookup

**Files:**
- Modify: `flybrain/lab.py`
- Test: `tests/test_lab.py` (existing `env` fixture: toy weights, `Gated` stub, `Fly`, tmp vault)

**Interfaces:**
- Consumes: Task 1 functions, Task 2 `save`/`load`/`AnswerStoreError`, `words.find`, `words.norm_text`.
- Produces (methods on `LabService`):
  - `start_answers(raw_items: list[dict]) -> str` — `parse_items` (ValueError propagates), queue a job in `self._jobs` with the same shape as Lab jobs plus `"total": total_trials(items)`; the thread runs under `self._lab_lock`: `train_answers` (trials appended to `job["trials"]`), `self_test`, then `save` under `self._vault_lock`, invalidate the answer cache, `job["result"] = self_test result`, state `done`. Any exception → `failed`, nothing saved.
  - `answers() -> dict` — `{"items": [...self_test items...], "score": {...}, "trained": str}` or `{"items": [], "score": None, "trained": None}`; a corrupt store → empty plus `"warning": str`.
  - `answer_for(text: str) -> dict | None` — load store (None/corrupt → None), find the trained cue appearing first in `norm_text(text)` via `find(cue, norm)`, return `answer(...)` for it (cached per (npz mtime+size, cue)), else None.

- [ ] **Step 1: Write the failing tests**

```python
def test_answers_job_trains_saves_and_scores(env): ...       # done; Answers/answers.npz exists; result score total == 2
def test_answers_job_failure_keeps_old_memory(env): ...      # train ok, then a Gated(fail_on=k) run fails; load() equals first save
def test_answers_validation_error_raises_before_queueing(env): ...  # start_answers([]) -> ValueError, no job added
def test_answer_for_finds_first_cue_any_case(env): ...       # trained cues hungry, sleepy; "Sleepy? are you HUNGRY" -> cue "sleepy"
def test_answer_for_thai_cue_inside_longer_text(env): ...    # cue หิว in "หิวข้าวมั้ย" -> answer dict
def test_answer_for_none_without_store_or_cue(env): ...
def test_answer_for_corrupt_store_is_none_and_answers_warns(env): ...
def test_chat_uses_old_memory_until_job_saves(env): ...      # gate closed mid-job: answer_for returns old winner; after done, cache refreshed (new npz)
def test_reset_stops_answers(env): ...                       # lab.reset(); answer_for(...) is None; answers()["items"] == []
def test_answer_simulations_go_through_run_exclusive(env): ... # fly.calls increases
```

- [ ] **Step 2: Run to verify they fail** — `.venv/Scripts/python -m pytest tests/test_lab.py -v -k answer` → FAIL (no method).
- [ ] **Step 3: Implement the three methods** (reuse `self._simulate`, `self._invalidate` pattern with a separate `self._answer_cache`).
- [ ] **Step 4: Run** `tests/test_lab.py` fully → PASS.
- [ ] **Step 5: Commit** — `feat: Lab trains and looks up answers`

---

### Task 4: API routes and chat `answer` field

**Files:**
- Modify: `flybrain/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Task 3 methods.
- Produces:
  - `POST /api/lab/answers/train` (same-origin dependency like `/api/lab/run`), body `{"items": [{"cue": str, "answer": str, "wrong": [str]}]}` → `{"job_id", "total"}`; `ValueError` → 422 with the message as `detail`.
  - `GET /api/lab/answers` → `LabService.answers()`.
  - `/api/talk` response gains `"answer": dict | None` (from `lab.answer_for(req.message)`; exceptions logged → None; lab missing → None). `/api/stimulate` and the error response carry `"answer": None`.
  - Progress reuses `GET /api/lab/jobs/{id}` (job also has `"total"`).

- [ ] **Step 1: Write the failing tests** — train route returns job id and 422 on `{"items": []}`; cross-origin POST refused like `/api/lab/run`; `GET /api/lab/answers` empty shape; `/api/talk` has `answer` key (None without store; dict after a stubbed `lab.answer_for`); `/api/stimulate` `answer` is None; lab unavailable → 503 on the new routes (existing catch-all) and talk `answer` None.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_api.py -v` → new tests FAIL.
- [ ] **Step 3: Implement** in `_lab_routes` and the talk/stimulate handlers (mirror `memories_for`).
- [ ] **Step 4: Run** full suite `.venv/Scripts/python -m pytest -q` → PASS.
- [ ] **Step 5: Commit** — `feat: answer training API and chat answer field`

---

### Task 5: Lab panel "Train it to answer" (web)

**Files:**
- Create: `web/answers.js`
- Modify: `web/lab.html` (panel markup after `.lab-layout`, script tag), `web/style.css`, `web/i18n.js`, `web/lab.js` (memory panel line), both HTML files `?v=2` → `?v=3`

**Interfaces:**
- Consumes: Task 4 routes; `t()`, `applyI18n()`, `LANG` from `i18n.js`; `el()` pattern.
- Produces: `<section id="answers" class="answers-panel">`; JS that
  - on load GETs `/api/lab/answers`; shows saved rows, else the example rows หิว→กิน (นอน, บิน), ง่วง→นอน (กิน, บิน), กลัว→บิน (กิน, นอน) (Thai mode) / hungry→eat (sleep, fly), sleepy→sleep (eat, fly), scared→fly (eat, sleep) (English);
  - each row: cue input, right-answer input, wrong-answers input (comma-separated, 1–3), remove button; "Add question" disabled at 10;
  - "Train" posts, polls `/api/lab/jobs/{id}` every 1 s showing "Training trial {i} of {n}…", disables the button while running;
  - shows per-row ✓/✗, "{a} of {n} flies answered '{w}'", and "{c} of {t} right";
  - shows the server's 422 message on validation errors;
  - fixed honest note: "The fly memorises these pairs; it doesn't understand them. About 10 questions is its limit."
  - `lab.js` memory panel adds "Trained answers: {c} of {t} right" when `GET /api/lab/answers` has items.

- [ ] **Step 1: Write** markup, `answers.js`, CSS (reuse `.how`, `.chip`, `.send`, `.ghost`, `.form-error`; works at 375 px), Thai entries for every new string.
- [ ] **Step 2: Verify** `node --check web/answers.js web/lab.js web/i18n.js`.
- [ ] **Step 3: Verify in the browser** — never against the person's real vault: add a `flybrain-scratch` entry to `.claude/launch.json` (same command, `"env": {"FLYBRAIN_VAULT": "<scratchpad>/vault"}`; if the launcher ignores `env`, wrap the command so the variable is set) and preview that: train the 3 example rows in English and in Thai → "3 of 3 right"; 11th row blocked; empty wrong answers → server message shown; phone width has no horizontal scroll; console has no errors.
- [ ] **Step 4: Commit** — `feat: Lab panel to train the fly to answer`

---

### Task 6: Chat answer block (web)

**Files:**
- Modify: `web/app.js`, `web/style.css`, `web/i18n.js`

**Interfaces:**
- Consumes: `res.answer` from `/api/talk` (Task 4).
- Produces: `answerBlock(answer) -> HTMLElement` appended right after `plainSummary(...)` in `renderCard` when `res.answer` is set (also on the feelings-only and unsensed cards if present): big line "The fly answers: {w}", line "{a} of {n} flies picked it" with a small bar per option, small print "The app found '{cue}' in your message; the brain chose from the answers you trained."

- [ ] **Step 1: Write** `answerBlock`, CSS, Thai entries.
- [ ] **Step 2: Verify** `node --check web/app.js`; browser: after Task 5 training, chat "หิวข้าวมั้ย" → block shows "กิน"; "Hungry?" in English mode → "eat"; a message without a cue → no block; phone width OK.
- [ ] **Step 3: Commit** — `feat: chat shows the fly's trained answer`

---

### Task 7: Pre-registered check on the real model

**Files:**
- Create: `tests/test_answer_gate.py` (`pytest.mark.slow`, skipped without real weights, like `tests/test_learning_gate.py`)

- [ ] **Step 1: Write** `test_three_by_three_reaches_full_score` — real rate model (setup as in `scripts/robustness_rate.py`), items หิว→กิน (นอน, บิน), ง่วง→นอน (กิน, บิน), กลัว→บิน (กิน, นอน), seeds 1–3: `self_test(...)["score"]["correct"] == 3` for each seed; and `test_untrained_cue_is_not_claimed` — `LabService.answer_for` on a message with no trained cue is None.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -m slow tests/test_answer_gate.py -v` → PASS (spike: 100% on all 3 seeds).
- [ ] **Step 3: Run** full suite `-q` (fast) → PASS. Update `README.md` Lab section with 3 lines on "Train it to answer" and its limit.
- [ ] **Step 4: Commit** — `test: real-model check for answer training; README`
