# The Fly Learns Words — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the simulated fly learn words as odors through dopamine-gated KC→MBON plasticity, measure the learning with a simulated T-maze, and keep the fly's memory in an editable Obsidian vault, served through a step-by-step Lab page.

**Architecture:**
- New pure units (`odor`, `plasticity`, `memory`, `tmaze`) wrap the existing verified `brain.simulate`, which gains per-trial rates.
- `protocol` runs experiments with an injectable simulator.
- `vault` persists per-word synapse factors and notes.
- `LabService` runs one background job at a time, sharing the brain lock with `FlyService`.
- A **validation gate** on the real connectome must pass before the API and UI tasks.

**Tech Stack:** Python 3.14 (existing `.venv`), numpy, scipy.sparse, PyYAML, FastAPI, pytest. Plain HTML/CSS/JS. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-10-27-fly-learns-words-design.md`

## Global Constraints

- **Base connectome:** the base connectome (`Weights.matrix`) is never modified in place. Memory is per-word multiplicative factors on KC→MBON synapses with positive base weight only.
- **Effective weight:** `w_eff = w_base · max(floor, Π_words f_word^scale_word)`, with floor = 0.05.
- **Pairing rule:** `f ← max(floor, f · (1 − η · aᵢ · dⱼ))`. CS− and odor-alone trials change nothing.
- **Extinction rule:** `f ← f + ε · aᵢ · (1 − f)`.
- **Words:** NFC, lower-case, surrounding whitespace and punctuation stripped. Valid if 1–30 characters remain (Thai allowed); otherwise HTTP 422. CS+ equal to CS− returns HTTP 409.
- **Odor code:** SHA-256 of the normalized word picks 3 distinct glomeruli from the sorted pool. Excluded from the pool, with reasons in YAML:
  - the CO₂ glomerulus;
  - the cVA pheromone glomerulus;
  - thermo- and hygro-sensory glomeruli.
- **Trials:** a trial is one `simulate` call of 1000 ms. The T-maze test uses `test_trials` = 10, one fly per trial.
- **Protocol defaults:** n = 6 pairings and m = 6 extinction trials. Custom n is 1–12 and m is 0–12. Presets default to a fresh fly.
- **All-or-nothing:** factors and notes are written only after every trial and the test succeed.
- **Vault location:** default `fruitflyVault/`, overridable with env `FLYBRAIN_VAULT`. `Welcome.md` is never touched. Nothing is ever hard-deleted; archive goes to `Archive/<timestamp>/`.
- **Locking:** one lab job runs at a time. Every `simulate` call (lab or chat) takes FlyService's brain lock.
- **Model notice:** the UI and every experiment note state that learning is a model extension beyond Shiu et al. 2024.
- **Validation gate (slow):**
  - KC activity 5–10% per word;
  - naive |PI| < 0.15 for 5 random pairs;
  - 6 appetitive pairings give PI > +0.2;
  - 6 aversive pairings give PI < −0.2;
  - extinction lowers |PI|;
  - an unrelated word's PI moves < 0.1;
  - one training trial takes < ~5 s.

  Gate assertions are never loosened to pass.
- **Commands:** `.venv/Scripts/python -m pytest …` from the repo root. Slow tests are marked `@pytest.mark.slow`.
- **Commit trailer:** every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Staging:** `git add` explicit paths only. Never stage `.gitignore`, `data/`, `fruitflyVault/` or `.superpowers/`.

## Review Focus

1. **Windows-unsafe word filenames** (`what?`, `con`, `a/b`, Thai text, trailing dot). `vault.slug(word)` must give a unique, valid Windows filename, and the word round-trips through the note's frontmatter. Test in Task 6.
2. **Same word in a different form** (`"Treat "`, `"TREAT"`, `"treat"`). These are one memory everywhere: odor code, vault note and chat lookup. Test in Task 2 (odor) and Task 6 (vault).
3. **User types a bad `memory_scale`** (`abc`, `2`, `-1`, missing). It is clamped to 0–1 or defaults to 1.0, with a warning; it never crashes. Test in Task 6.
4. **A word inside a longer chat message.** "treats" must not match "treat" in space-separated scripts. Thai has no spaces, so a learned Thai word matches as a substring. Test in Task 7.
5. **Vault edited while a memory-mode job runs.** The job re-syncs the vault immediately before writing back, so the user's other edits made during the job (deleted notes, changed scales) are kept, and only the trained word's factors and note are written. Test in Task 6 (`apply_experiment` re-sync) and Task 7.

---

## File Structure

| Path | Responsibility |
|---|---|
| `config/memory.yaml` | Glomerulus exclusions, cell-type patterns, MBON sign table with citations, learning and T-maze parameters |
| `flybrain/memory_config.py` | `MemoryConfig` + `load_memory_config(path, weights)`: resolves rows, KC→MBON synapse positions, MBON→DAN compartment map |
| `flybrain/odor.py` | `normalize_word`, `odor_code`, `odor_inputs` |
| `flybrain/plasticity.py` | `kc_active`, `compartment_dopamine`, `learn`, `extinguish` (pure) |
| `flybrain/memory.py` | `WordMemory`, `combined_factor`, `effective_weights` |
| `flybrain/tmaze.py` | `drive`, `preference` (pure) |
| `flybrain/protocol.py` | `ProtocolRequest`, `run_protocol(...)`: presets/custom, trial log, result |
| `flybrain/vault.py` | `Vault`: sync, read/write notes and `.npz`, archive, warnings |
| `flybrain/lab.py` | `LabService`: jobs, memory-mode write-back, `memories_for(text)` cache |
| `flybrain/service.py` (modify) | `FlyService.run_exclusive(fn)` shared brain lock |
| `flybrain/brain.py`, `models.py` (modify) | `FiringRates.trial_hz` |
| `flybrain/api.py` (modify) | `/api/lab/*`, `memories` in chat responses |
| `web/lab.html`, `web/lab.js`, `web/style.css`, `web/index.html`, `web/app.js` | Lab page, header link, chat memory line |
| `scripts/calibrate_memory.py` | Prints calibration sweeps (odor rate, η, β) on the real connectome |
| `tests/test_*.py` | One file per unit + `tests/test_learning_gate.py` (slow) |

---

### Task 1: Memory config + per-trial rates

**Files:**
- Create: `config/memory.yaml`, `flybrain/memory_config.py`, `tests/test_memory_config.py`
- Modify: `flybrain/models.py` (FiringRates), `flybrain/brain.py` (return), `tests/test_brain.py`

**Interfaces:**
- Consumes: `Weights` (matrix CSR row = pre, col = post; `cell_types`; `index_of`).
- Produces:
  - `FiringRates.trial_hz: np.ndarray | None = None`, shaped `[N, trials]`. `simulate` always fills it.
  - `MemoryConfig` dataclass (`flybrain/memory_config.py`) with fields:
    - `glomeruli: list[str]` (sorted pool after exclusions) and `orn_rows: dict[str, np.ndarray]`;
    - `kc_rows`, `mbon_rows`, `pam_rows`, `ppl1_rows` (all `np.ndarray`);
    - `mbon_sign: np.ndarray`, aligned with `mbon_rows`, values +1/−1/0;
    - `syn_pos: np.ndarray`: indices into `weights.matrix.data` of KC→MBON synapses with data > 0, in CSR order;
    - `syn_pre: np.ndarray` and `syn_post: np.ndarray`: row/col indices of those synapses;
    - `syn_key: np.ndarray`: `[S, 2]` int64 (pre_root, post_root);
    - `mbon_dans: dict[int, tuple[np.ndarray, np.ndarray]]`: MBON row → (DAN rows, synapse-count weights) for PAM ∪ PPL1 DANs with ≥ `dan_min_synapses` synapses onto it;
    - `params: dict`: everything under `params:` in YAML.
  - `load_memory_config(path: Path, weights: Weights) -> MemoryConfig`. Raises `ValueError` naming the key on missing or invalid YAML.

- [ ] **Step 1: Write `config/memory.yaml`.**
  - **Glomerulus exclusions:** every glomerulus whose `ORN_<g>` type exists but carries innate meaning: CO₂ (V), cVA (DA1), and thermo/hygro (VP*). Each has a `reason`, and the list must use the actual names in the index.
  - **Cell-type patterns** (regex on `primary_type`): KC `^KC`, MBON `^MBON`, PAM `^PAM`, PPL1 `^PPL10[1-8]$`.
  - **`mbon_sign`:** map every MBON type present (MBON01…MBON35, `-like` variants) to +1 (approach), −1 (avoid) or 0 (unknown). Source each from Aso et al. 2014b *eLife* "Mushroom body output neurons encode valence and guide memory-based action selection", with each entry's `citation` naming the figure or table. Map FlyWire MBONxx numbering to Aso compartment names via the hemibrain/FlyWire type tables; record the mapping. Unknown means 0, never a guess.
  - **`params`** (starting values; Task 5 calibrates them):

    | Key | Value |
    |---|---|
    | `odor_rate_hz` | 100 |
    | `kc_threshold_hz` | 2 |
    | `dan_rate_hz` | 200 |
    | `dan_ref_hz` | 50 |
    | `dan_min_hz` | 5 |
    | `dan_min_synapses` | 5 |
    | `eta` | 0.5 |
    | `epsilon` | 0.2 |
    | `floor` | 0.05 |
    | `beta` | 0.05 |
    | `test_trials` | 10 |
    | `trial_ms` | 1000 |

  - **`natural`:** `{reward: sugar, punishment: bitter}` (channel ids in `channels.yaml`, run at `high`).
- [ ] **Step 2: Write failing tests** in `tests/test_memory_config.py` on a toy `Weights`. Use 2 ORN types (`ORN_A`, `ORN_V` with V excluded), 2 KCs, 2 MBONs, 1 PAM and 1 PPL101, built directly as a CSR. Tests:
  - `test_pool_excludes`: `glomeruli == ["A"]`.
  - `test_syn_pos_only_kc_to_mbon_positive`: an inhibitory KC→MBON (negative) and a KC→KC synapse are excluded; `matrix.data[syn_pos]` are all > 0.
  - `test_mbon_dans_threshold`: a DAN with 4 synapses onto an MBON is excluded at `dan_min_synapses` = 5, and one with 6 is included.
  - `test_missing_key_raises`: `ValueError` contains "params.eta".
  - `test_real_config_loads`: `skipif` the weights are absent. Checks: `len(glomeruli) >= 40`; `kc_rows.size == 5177`; `ppl1_rows.size == 16`; at least one MBON has sign +1 and at least one has −1; every MBON row has at least one DAN in `mbon_dans` or is listed in a returned warning.
  - In `tests/test_brain.py`: `test_trial_hz_shape_and_mean`: `trial_hz.shape == (N, T)` and `trial_hz.mean(1) ≈ mean_hz`.
- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest tests/test_memory_config.py tests/test_brain.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement.**
  - `brain.simulate` returns `trial_hz=rate.astype(np.float32)`.
  - `load_memory_config` finds `syn_pos` by iterating KC rows' CSR slices and keeping entries whose column is an MBON row and whose data is > 0.
- [ ] **Step 5:** Run the Step 3 command, then the full default suite. Expected: all pass.
- [ ] **Step 6:** Commit `feat: memory config and per-trial firing rates`.

### Task 2: Odor coding

**Files:** Create `flybrain/odor.py`, `tests/test_odor.py`

**Interfaces:**
- Consumes: `MemoryConfig.glomeruli`, `orn_rows`, `params["odor_rate_hz"]`.
- Produces:
  - `normalize_word(s: str) -> str`: raises `ValueError("invalid word")` if empty or over 30 characters after normalising.
  - `odor_code(word: str, pool: list[str]) -> list[str]`: 3 sorted glomeruli.
  - `odor_inputs(word: str, mcfg: MemoryConfig, rate_hz: float | None = None) -> dict[int, float]`.

- [ ] **Step 1: Write failing tests:**
  - `test_normalize`: `" Treat! "`, `"TREAT"` and `"treat"` all become `"treat"`; `"นี่น้ำตาล"` is kept; `"!!!"`, `""` and 31 characters raise.
  - `test_code_deterministic`: equal for two calls; 3 distinct entries; all in the pool.
  - `test_code_independent_of_case` (Review Focus 2): `odor_code(normalize_word("Treat "))` equals that of `"treat"`.
  - `test_code_never_excluded`: 200 random words never pick an excluded glomerulus (toy pool).
  - `test_inputs_cover_orns`: the rows are exactly the union of `orn_rows` for the code, each at `odor_rate_hz`.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_odor.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use the bytes of `hashlib.sha256(word.encode("utf-8")).digest()` to drive a sample without replacement: `numpy.random.default_rng(int.from_bytes(digest[:8], "big")).choice(len(pool), 3, replace=False)`.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat: word-to-odor coding`.

### Task 3: Plasticity + per-word memory

**Files:** Create `flybrain/plasticity.py`, `flybrain/memory.py`, `tests/test_plasticity.py`, `tests/test_memory.py`

**Interfaces:**
- Consumes: `MemoryConfig` (`syn_pre`, `syn_post`, `mbon_dans`, `kc_rows`, `params`).
- Produces:
  - `kc_active(mean_hz: np.ndarray, mcfg) -> np.ndarray[bool]`: over `syn_pre`, one value per synapse.
  - `compartment_dopamine(mean_hz, mcfg) -> np.ndarray[float]`: per synapse, `dⱼ` clipped to 0–1, using the synapse-count-weighted mean DAN rate of the post MBON. It is 0 when that MBON has no DANs.
  - `learn(factors: np.ndarray, mean_hz: np.ndarray, mcfg) -> np.ndarray`: the pairing rule.
  - `extinguish(factors, mean_hz, mcfg) -> np.ndarray`: the extinction rule.
  - `WordMemory(word: str, factors: np.ndarray, scale: float = 1.0)`: `factors` is aligned with `syn_pos`, length S, initial ones.
  - `combined_factor(memories: list[WordMemory], floor: float) -> np.ndarray`.
  - `effective_weights(base: Weights, memories: list[WordMemory], mcfg) -> Weights`: a new `Weights` sharing `root_ids`, `cell_types` and `index_of`, with `matrix.data` copied and multiplied at `syn_pos`. With no memories, it returns `base` itself.

- [ ] **Step 1: Write failing tests** on a toy `MemoryConfig` with 3 synapses:
  - `test_learn_only_coincident`: KC active plus dopamine 1 gives `f = 1 − η`. KC inactive gives no change. Dopamine 0 gives no change.
  - `test_learn_floor`: 20 repeated learns stay ≥ 0.05.
  - `test_extinguish_toward_one_never_past`: from 0.2 it rises and stays ≤ 1. An inactive KC gives no change.
  - `test_combined_order_independent` (in `test_memory.py`): two word memories in either order give equal results.
  - `test_scale_zero_is_identity`: `effective_weights(base, [WordMemory(w, f, 0.0)])` has data equal to base.
  - `test_remove_word_restores`: combined for [a, b] then [a] equals combined for [a].
  - `test_effective_weights_does_not_mutate_base`: base `matrix.data` is unchanged after the call.
  - `test_only_syn_pos_changes`: the data differs only at `syn_pos`.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_plasticity.py tests/test_memory.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** In `combined_factor`, compute `exp(Σ scale·log f)` and clip to `[floor, 1]`.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat: KC-MBON plasticity and per-word memory factors`.

### Task 4: T-maze + protocol runner

**Files:** Create `flybrain/tmaze.py`, `flybrain/protocol.py`, `tests/test_tmaze.py`, `tests/test_protocol.py`

**Interfaces:**
- Consumes: Tasks 1–3, plus the existing `stimulus.plan_to_inputs` and `channels` `Config` (for natural mode).
- Produces:
  - `tmaze.drive(trial_hz: np.ndarray, mcfg) -> np.ndarray`: per trial, `Σ mbon_sign · rate` over `mbon_rows`.
  - `tmaze.preference(drive_a, drive_b, beta: float, seed: int) -> dict`: returns `{"pi", "se", "n_a", "n_b", "choices"}`. `pi = (n_a − n_b)/n`, and `se = 2·sqrt(p(1−p)/n)` with `p = n_a/n`.
  - `protocol.ProtocolRequest` dataclass with fields:
    - `preset`: naive | appetitive | aversive | extinction | custom;
    - `cs_plus: str` and `cs_minus: str | None`;
    - `signal`: reward | punishment;
    - `mode`: optogenetic | natural;
    - `pairings: int = 6` and `extinction: int = 6`.

    `ProtocolRequest.validate()` normalizes the words and raises `ValueError` (invalid) or `SameWordError` (CS+ equals CS−). Presets fix the signal and the trial structure as in the spec §7 table.
  - `protocol.run_protocol(req, base: Weights, mcfg, memories: dict[str, WordMemory], simulate_fn, settings: SimSettings, channels_cfg=None, on_trial=None) -> dict`:
    - Returns `{"trials": [...], "result": {...}, "updated": WordMemory | None}`.
    - Each trial entry: `{"i", "kind": pair|cs_minus|extinction|test, "word", "signal", "dan_hz", "flag": None|"weak_dopamine"}`.
    - `result`: `{"pi", "se", "n_a", "n_b", "a", "b", "interpretation", "params": {eta, epsilon, beta, ...}}`.
    - It never mutates `memories`; the caller decides whether to persist `updated`.
    - `on_trial(entry)` is called after each trial.

- [ ] **Step 1: Write failing tests.**
  - **`test_tmaze.py`:**
    - `test_equal_drives_near_zero`: |pi| ≤ 0.3 at n = 10, and it is 0 in expectation over 200 seeds with β·Δ = 0.
    - `test_sign_follows_table`.
    - `test_seeded_deterministic`.
  - **`test_protocol.py`**, with a stub `simulate_fn` that records `(inputs keys, weights.matrix.data checksum)` and returns fixed `FiringRates`:
    - `test_appetitive_order`: the trial kinds alternate pair, cs_minus ×6, then 2 test runs. Pair trials include PAM rows; cs_minus trials do not.
    - `test_aversive_uses_ppl1`
    - `test_extinction_preset`: 6 pair, 6 cs_minus, then 6 extinction trials with no DAN rows, then the test.
    - `test_test_uses_updated_weights`: the test-run checksum differs from the first trial's.
    - `test_failure_returns_no_update`: the stub raises on trial 3; `run_protocol` raises, and the passed `memories` dict is unchanged.
    - `test_natural_mode_flags_weak_dopamine`: stub DAN rates below `dan_min_hz` give `flag == "weak_dopamine"`.
    - `test_same_word_rejected`: `SameWordError`.
    - `test_naive_has_no_training_trials`.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_tmaze.py tests/test_protocol.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Pair trial inputs = `odor_inputs(cs_plus)` plus the teaching signal:
    - optogenetic: `{row: dan_rate_hz for row in pam_rows or ppl1_rows}`;
    - natural: `plan_to_inputs(StimulusPlan([(channel, "high")], None), channels_cfg, index_of)`.
  - Combine overlapping inputs by summing (same rule as `plan_to_inputs`).
  - Settings: `SimSettings(trials=1, sim_ms=trial_ms)` for training; `trials=test_trials` for tests.
  - The interpretation string is one sentence, e.g. "Flies approached 'treat' (PI +0.42)".
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat: T-maze preference index and experiment protocols`.

### Task 5: Calibration + validation gate (real connectome)

**Files:** Create `scripts/calibrate_memory.py`, `tests/test_learning_gate.py`. Modify `config/memory.yaml` (`params` values only).

**Interfaces:**
- Consumes: Tasks 1–4, `brain.simulate`, `load_weights`.
- Produces: calibrated `params` in YAML, and the slow gate tests.

- [ ] **Step 1: Write `scripts/calibrate_memory.py`** (style of the existing scripts). It prints:
  1. **KC active fraction** for 5 fixed words across `odor_rate_hz ∈ {50, 100, 150, 200, 300}`.
  2. **DAN rates** in optogenetic and natural modes.
  3. **Appetitive PI** after 6 pairings across `eta ∈ {0.1, 0.3, 0.5, 0.8}`.
  4. **Naive |PI|** over 5 word pairs across `beta ∈ {0.01, 0.03, 0.1, 0.3}`.
  5. **Wall time per training trial.**
- [ ] **Step 2: Run it** and choose values, in this order:
  1. the lowest `odor_rate_hz` giving 5–10% active KCs;
  2. the smallest β keeping naive |PI| < 0.15 while appetitive PI can exceed 0.2;
  3. η giving appetitive PI of about 0.3–0.6.

  Write the values into `memory.yaml`, with a comment giving the date and the script output summary. **If no `odor_rate_hz` in 20–300 Hz gives 5–10%, or no η gives the published direction, STOP and report BLOCKED with the sweep output.** Do not change the rules or tests to compensate.
- [ ] **Step 3: Write `tests/test_learning_gate.py`** (all slow; module fixture loads the real weights and config; fresh fly per test). Tests:
  - `test_kc_sparse`: 5 words, each KC active fraction is in [0.05, 0.10].
  - `test_naive_indifferent`: 5 fixed word pairs, each |PI| < 0.15.
  - `test_appetitive`: PI > 0.2.
  - `test_aversive`: PI < −0.2.
  - `test_extinction_reduces`: |PI after extinction| < |PI after aversive|.
  - `test_specificity`: train "treat" appetitively; the PI of an unrelated word with no shared glomeruli vs air changes by < 0.1.
  - `test_natural_mode_reports`: informational; prints DAN rates; never fails except on exception.
  - `test_trial_speed`: one training trial < 5 s.
- [ ] **Step 4:** Run `.venv/Scripts/python -m pytest tests/test_learning_gate.py -m slow -v -s`. Expected: all pass. Record PIs and timings in the commit body.
- [ ] **Step 5:** Commit `test: learning validation gate on the real connectome`.

### Task 6: Vault

**Files:** Create `flybrain/vault.py`, `tests/test_vault.py`

**Interfaces:**
- Consumes: `WordMemory`, `MemoryConfig.syn_key`.
- Produces `Vault(root: Path, mcfg)` with:
  - `slug(word) -> str` (static): a Windows-safe, unique, reversible-by-frontmatter filename stem. Reserved names (`con`, `aux`, `nul`, `com1`…) get a suffix; illegal characters `<>:"/\|?*` and a trailing dot or space are percent-encoded.
  - `sync() -> dict[str, WordMemory]`:
    - re-reads changed files (by mtime);
    - a deleted word note moves its `.npz` to `Archive/<timestamp>/`;
    - malformed notes and bad or mismatched `.npz` files are skipped with warnings;
    - `memory_scale` is clamped to [0, 1]; non-numeric or missing values become 1.0 with a warning;
    - app-written fields edited by the user are noted in warnings and restored on the next write.
  - `warnings: list[str]`, reset on each sync.
  - `apply_experiment(updated: WordMemory, request: ProtocolRequest, trials: list, result: dict, glomeruli: dict[str, list[str]]) -> Path`:
    - re-syncs first;
    - writes `Memory/<slug>.npz` (keys `pre_root`, `post_root`, `factor` for entries ≠ 1), the word note, the experiment note, and `Fly.md`;
    - all writes are atomic (temp file then `os.replace`);
    - returns the experiment note path.
  - `reset() -> Path`: moves `Words/`, `Memory/` and `Fly.md` to `Archive/<timestamp>/` and returns that path.
  - `summary() -> list[dict]`: `[{word, valence, pi_vs_air, memory_scale, glomeruli}]`.
  - Note formats follow spec §8 exactly, including frontmatter keys and `[[links]]`.

- [ ] **Step 1: Write failing tests** (`tmp_path` vault, toy `mcfg`):
  - `test_roundtrip`
  - `test_slug_windows_safe` (Review Focus 1): `what?`, `con`, `a/b`, `"tree."`, Thai text. Each slug creates a file on disk, and the slugs are all distinct.
  - `test_same_word_forms_one_note` (Review Focus 2)
  - `test_delete_note_archives_npz`
  - `test_memory_scale_edit_applies`
  - `test_bad_memory_scale_clamped` (Review Focus 3): values `abc`, `2`, `-1`, missing.
  - `test_app_fields_restored`
  - `test_malformed_note_warns`
  - `test_mismatched_npz_refused`
  - `test_atomic_write_no_partial`: monkeypatch `os.replace` to raise; the target file is unchanged or absent.
  - `test_reset_archives`
  - `test_welcome_untouched`
  - `test_apply_experiment_resyncs_first` (Review Focus 5): delete another word's note between `sync()` and `apply_experiment`; that word is not rewritten.
  - `test_experiment_note_has_model_notice`
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_vault.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use PyYAML for frontmatter between `---` lines. Valence: `approach` if `pi_vs_air > 0.1`, `avoid` if `< −0.1`, otherwise `neutral`.
- [ ] **Step 4:** Run again. Expected: PASS.
- [ ] **Step 5:** Commit `feat: Obsidian vault as the fly's memory`.

### Task 7: Lab service + API + chat memories

**Files:**
- Create: `flybrain/lab.py`, `tests/test_lab.py`
- Modify: `flybrain/service.py`, `flybrain/api.py`, `tests/test_service.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: Tasks 1–6, `FlyService`.
- Produces:
  - **`FlyService.run_exclusive(fn: Callable[[], T]) -> T`:** the existing waiting-counter plus `_sim_lock` logic, extracted. `_run` uses it; behavior is unchanged and existing tests stay green.
  - **`LabService(weights, mcfg, vault, fly_service, channels_cfg, settings, simulate_fn=brain.simulate)`** with:
    - `start(req: ProtocolRequest, fly: "fresh"|"memory") -> str` (job id). Jobs run in a `threading.Thread`. A lab lock makes jobs sequential, and the job state stays `queued` until it gets the lab lock. Each `simulate_fn` call is wrapped in `fly_service.run_exclusive`.
    - `job(job_id) -> dict`: `{state, trials, result?, error?, vault_note?}`.
    - `memory() -> dict`: `{words, warnings}`.
    - `reset() -> str`.
    - `odor(word) -> dict`: `{word, glomeruli}`.
    - `memories_for(text) -> list[dict]` (at most 3): `[{word, valence, pi_vs_air}]`, cached by `(word, factor checksum)` and invalidated after any write or reset.
  - In **memory mode**, the job syncs the vault at start for `memories`, and on success calls `vault.apply_experiment` (which re-syncs). In **fresh mode**, it uses empty memories and does not write the vault.
  - **Word matching in `memories_for`:** normalize the text. For each learned word:
    - if the word contains no characters from a space-separated script (it is Thai or another script written without spaces), match it as a substring;
    - otherwise match it with `\b` word boundaries.
  - **Routes** (spec §9):
    - `POST /api/lab/run` (pydantic body; 422 for invalid words; 409 for `SameWordError`)
    - `GET /api/lab/jobs/{id}` (404 for an unknown id)
    - `GET /api/lab/memory`
    - `POST /api/lab/reset`
    - `GET /api/lab/odor?word=` (422 for an invalid word)
  - `/api/talk` adds `memories: lab.memories_for(message)`, and `/api/stimulate` adds `memories: []`. `_internal_error()` includes `memories: []`.
  - `create_app(service=None, lab=None)`: when loading real files, it also builds the `MemoryConfig` (`config/memory.yaml`), the `Vault` (env `FLYBRAIN_VAULT`, default `PROJECT_ROOT / "fruitflyVault"`) and the `LabService`.

- [ ] **Step 1: Write failing tests.**
  - **`test_service.py`:** `test_run_exclusive_serializes` (two threads, no overlap) and `test_run_exclusive_counts_waiting`.
  - **`test_lab.py`** (stub `simulate_fn`, `tmp_path` vault):
    - `test_job_lifecycle_fresh_no_vault_write`
    - `test_job_memory_mode_writes`
    - `test_jobs_sequential`: a second job stays `queued` until the first is done.
    - `test_failed_job_no_write`
    - `test_memories_for_word_boundary` (Review Focus 4): "treats" does not match "treat", and "i love treat!" does.
    - `test_memories_for_thai_substring`: a learned "น้ำตาล" matches inside "นี่น้ำตาลจ้า".
    - `test_memories_cache_invalidated_after_job`
    - `test_vault_edit_during_job_kept` (Review Focus 5): during a stubbed slow job, set another word's `memory_scale` to 0; after the job, that note still has 0.
  - **`test_api.py`** (stub lab):
    - `test_lab_run_422_invalid_word`
    - `test_lab_run_409_same_word`
    - `test_lab_job_404`
    - `test_talk_includes_memories`
    - `test_stimulate_memories_empty`
    - `test_internal_error_has_memories`
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_service.py tests/test_lab.py tests/test_api.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the Step 2 command, then the full default suite. Expected: all pass.
- [ ] **Step 5: Smoke run** against the real files:
  1. Start uvicorn on port 8000.
  2. `POST /api/lab/run` the appetitive preset with fresh fly, words "treat"/"tree"; poll until `done`. Record the PI and wall time.
  3. Run the same in memory mode against a temporary vault: set `FLYBRAIN_VAULT` to a folder in the scratchpad, never the user's `fruitflyVault`. Confirm the notes appear.
  4. Stop the server.
- [ ] **Step 6:** Commit `feat: lab service, lab API and learned-word lines in chat`.

### Task 8: Lab page + chat memory line

**Files:** Create `web/lab.html`, `web/lab.js`. Modify `web/style.css`, `web/index.html` (header link "🧪 Lab"), `web/app.js` (memory lines).

**Interfaces:**
- Consumes: the Task 7 API.
- Produces: the page.

- [ ] **Step 1: Build `lab.html` and `lab.js`** to match spec §9 and the approved mockup (option B: steps ① Experiment, ② Words, ③ Run).
  - Reuse `style.css` tokens and the patterns from `app.js`: `textContent` only, a busy guard, and `setBusy` in `finally`.
  - Word chips use `GET /api/lab/odor`, debounced at 300 ms. Show an overlap warning when the CS+ and CS− glomeruli intersect.
  - Poll `GET /api/lab/jobs/{id}` every 1 s and fill the trial strip, with ⚠ for `weak_dopamine`.
  - **T-maze:** an inline SVG with `result.n_a + result.n_b` dots animated from the stem into the arms, according to `choices`. Under `prefers-reduced-motion`, place them without animation. Show the PI ± SE and the interpretation.
  - **Memory panel:** list from `GET /api/lab/memory`, plus warnings, plus Reset fly with `confirm()`.
  - **Model notice line**, exact text: "Learning is a model extension: the published connectome model (Shiu et al. 2024) has no plasticity."
  - The spelling tooltip on word inputs, exact text: "The fly smells each word as a fixed odor; spelling means nothing to it."
- [ ] **Step 2: Chat page changes.**
  - The header gets a link to `lab.html`.
  - In `renderCard`, each `res.memories` entry adds a line `Remembers '<word>' → <valence> (PI ±x.xx)`.
- [ ] **Step 3: Browser check** with the real server:
  - Run appetitive in fresh mode, then memory mode with `FLYBRAIN_VAULT` pointed at a scratchpad copy.
  - Check: memory panel updates; chat "here's a treat" shows the memory line; editing `memory_scale: 0` in the scratch vault makes the line disappear on the next message; reset archives.
  - Check reduced motion and 375 px width.
  - Take screenshots of step ③ and the memory panel.
- [ ] **Step 4:** Run the full default suite once. Expected: still green.
- [ ] **Step 5:** Commit `feat: lab page with animated T-maze and chat memory lines`.

---

## Self-review notes

- **Spec coverage:**

  | Spec section | Covered by |
  |---|---|
  | §1 criteria 1–5, 8 | Task 5 gate |
  | §1 criteria 6, 7 | Tasks 6 and 8 |
  | §2 | Task 1 |
  | §4 | Task 2 |
  | §5 | Tasks 3 and 4 |
  | §6 | Task 4 |
  | §7 | Task 4 |
  | §8 | Task 6 |
  | §9 | Tasks 7 and 8 |
  | §10 | Tasks 4, 6, 7 |
  | §11 | the matching tasks |
  | §12 | nothing built |

- **Spec additions decided here** (flag to reviewer):
  - `FiringRates.trial_hz` (the T-maze needs per-fly rates);
  - `FlyService.run_exclusive` (shared lock);
  - `/api/stimulate` returns `memories: []` (it carries no message text);
  - Thai-substring word matching;
  - the reference Aso et al. 2014b *eLife* (MBON valence) for the sign table.
