# Talk With a Fruit Fly — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local website where a typed message is translated by Claude into fly sensory stimuli, a whole-brain LIF simulation of the FlyWire v783 connectome runs on them, and a fly illustration shows the resulting behaviors.

**Architecture:** This is a Python package `flybrain/` built from small units: config loader, translator, brain, readout, service, and API. A FastAPI server serves a static HTML/JS page and loads the precomputed signed weight matrix once at startup. The brain is a pure function over a sparse matrix, gated by a "paper check" test before any UI work starts.

**Tech Stack:** Python 3.14 (existing `.venv`), numpy, scipy (sparse), pandas/duckdb (existing), FastAPI + uvicorn, anthropic SDK, PyYAML, pytest. Frontend: plain HTML/CSS/JS with inline SVG.

**Spec:** `docs/superpowers/specs/2026-10-27-talk-with-fruit-fly-design.md`

## Global Constraints

- **Deviation from spec §4 Engine (flag to user before Task 3):**
  - Use **scipy.sparse CSR row-slicing** instead of PyTorch.
  - Reasons:
    1. Per step, only rows of neurons that spiked are multiplied, which is far cheaper than a full sparse×dense product.
    2. It avoids a heavy torch dependency on Python 3.14.
  - Consequence: no GPU path. If the user rejects this, Task 3's interface stays the same and only the body changes.
- **LIF values (spec §4):**
  - Resting/reset potential −52 mV, threshold −45 mV
  - Membrane time constant 20 ms, refractory 2.2 ms
  - Synaptic time constant 5 ms, delay 1.8 ms (= 18 steps)
  - Weight 0.275 mV × syn_count × sign
  - dt 0.1 ms, 1000 ms per run, 10 trials (configurable)
- **Intensity rates:** low/med/high = 50/100/200 Hz, set per channel in YAML.
- **Validation totals:** total synapses 50,666,648; 3,732,460 whole-brain directed edges; 138,584 neurons in the edge list.
- **Message limits:** 1–500 characters after strip. Reject on both client and server (HTTP 422).
- **Timeouts and caches:**
  - Simulation abort after 60 s wall time.
  - LRU result cache of 64 entries.
  - One simulation at a time.
- **Readout defaults:** top-neuron list length 10. Glow threshold 5 Hz, full glow at 50 Hz (per-behavior YAML).
- **Translator:**
  - Model `claude-opus-5-5`, overridable with the `FLYBRAIN_MODEL` env var.
  - Key from `ANTHROPIC_API_KEY`.
  - One retry on bad output.
- **Footer text (exact):** "Model of anatomical connectivity, not a recording of a living fly." plus FlyWire attribution and a CC BY-NC 4.0 link.
- **Looming note (exact):** "shortcut: stimulates visual projection neurons directly, not the eye".
- **Pytest markers:** `slow` (real connectome) and `live` (real API) are excluded by default.
- **Dependencies and `requirements-lock.txt`:**
  - New deps go in `requirements.txt`.
  - `requirements-lock.txt` is UTF-16 (PowerShell `pip freeze`). Regenerate it with `.venv/Scripts/python -m pip freeze > requirements-lock.txt` from Git Bash, which writes UTF-8. Mention that in the commit.
- **Commands:**
  - All `python`/`pytest` commands use `.venv/Scripts/python -m …` from the repo root.
- **Commit trailer:** every commit ends with:

  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Review Focus

1. **Non-English or emoji messages** (the user writes in Thai and English). A message like "นี่น้ำตาล 🍬" must translate like the English equivalent. Owned by Task 6 (live test case) and Task 8 (API accepts UTF-8 up to 500 *characters*, not bytes).
2. **Duplicate or conflicting channels from the translator** (e.g. sugar twice, or `unmapped` set *and* channels non-empty). Normalize: dedupe keeping the highest intensity, and treat non-empty `channels` as mapped, ignoring `unmapped`. Owned by Task 6.
3. **A second message while a simulation runs.** It must queue and then get its own correct answer, not an error or the other request's result. Owned by Task 7.
4. **Translator picks a channel disabled at startup** (IDs failed the check). It must be dropped, never simulated. If nothing remains, the result is unmapped. Owned by Task 6.
5. **Same message twice.** The second reply comes from cache (`sim_info.cached == true`) and is identical. Owned by Task 7.

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | pytest config + markers only |
| `requirements.txt` | add scipy, pyarrow, fastapi, uvicorn, anthropic, pyyaml, pytest, httpx |
| `scripts/build_brain_weights.py` | CLI: raw CSV → `data/processed/brain_weights.npz` + `neuron_index.parquet` |
| `flybrain/__init__.py` | empty |
| `flybrain/models.py` | dataclasses shared by all units |
| `flybrain/weights.py` | `build_weights()` (pure, testable) + `load_weights()` |
| `flybrain/channels.py` | load/validate `config/channels.yaml` |
| `config/channels.yaml` | channels, behaviors, IDs, citations |
| `flybrain/brain.py` | `simulate()` |
| `flybrain/readout.py` | `read()` |
| `flybrain/translator.py` | `translate()` |
| `flybrain/service.py` | `FlyService`: wiring, cache, lock, baseline, suppression run |
| `flybrain/api.py` | FastAPI app + static serving |
| `web/index.html`, `web/app.js`, `web/style.css` | chat page, cards, inline fly SVG |
| `tests/…` | one test file per unit + `tests/fixtures/` |

---

### Task 1: Project setup + weight builder

**Files:**
- Create: `pyproject.toml`, `flybrain/__init__.py`, `flybrain/models.py`, `flybrain/weights.py`, `scripts/build_brain_weights.py`, `tests/test_weights.py`, `tests/fixtures/connections_tiny.csv`
- Modify: `requirements.txt`, `requirements-lock.txt`

**Interfaces:**
- Produces:
  - `flybrain.models.Weights` (dataclass) with fields:
    - `matrix: scipy.sparse.csr_matrix` — shape `[N, N]`, row = pre, col = post, value = signed synapse count (float32)
    - `root_ids: np.ndarray[int64]` — length `N`
    - `cell_types: list[str | None]` — length `N`
    - `index_of: dict[int, int]`
  - `flybrain.weights.build_weights(connections: pd.DataFrame, cell_types: pd.DataFrame) -> Weights`
    - `connections` has the columns `pre_root_id`, `post_root_id`, `neuropil`, `syn_count`, `nt_type`.
    - `cell_types` has the columns `root_id`, `primary_type`.
  - `flybrain.weights.save_weights(w: Weights, npz_path: Path, index_path: Path) -> None`
  - `flybrain.weights.load_weights(npz_path: Path, index_path: Path) -> Weights`
  - `flybrain.weights.NT_SIGN: dict[str, int]` — `{"GABA": -1, "GLUT": -1}`; every other value, including missing, is `+1`.
    - Before finalizing, verify against the Shiu et al. model repository (`github.com/philshiu/Drosophila_brain_model`, the connectivity-building code). If it differs, match the repo and add a one-line comment citing it.

- [ ] **Step 1: Add deps and pytest config.**
  - Append the deps from File Structure to `requirements.txt`.
  - `pyproject.toml` contains `[tool.pytest.ini_options]` with `markers = ["slow: uses real connectome", "live: calls real Claude API"]`, `addopts = "-m 'not slow and not live'"` and `testpaths = ["tests"]`.
  - Run `.venv/Scripts/python -m pip install -r requirements.txt`. Expected: installs without error.
- [ ] **Step 2: Write the fixture and failing tests.**
  - `connections_tiny.csv` has 5 rows over neurons 1, 2, 3:
    - `1→2 ME_L 4 ACH`
    - `1→2 LO_L 6 ACH` (same pair, second neuropil)
    - `2→3 ME_L 3 GABA`
    - `3→1 ME_L 2 GLUT`
    - `1→3 ME_L 5 DA`
  - Tests in `tests/test_weights.py`:
    - `test_pairs_summed_over_neuropils`: `matrix[i1, i2] == 10`.
    - `test_signs`: `matrix[i2, i3] == -3`, `matrix[i3, i1] == -2`, `matrix[i1, i3] == 5`.
    - `test_index_alignment`: `root_ids[index_of[r]] == r` for all r, and `N == 3`.
    - `test_roundtrip`: save then load into `tmp_path`; matrices equal (`(a != b).nnz == 0`) and `root_ids` equal.
    - `@pytest.mark.slow test_real_totals`: build from `data/raw/connections_princeton.csv.gz`:
      - `abs(matrix).sum() == 50_666_648`
      - `matrix.nnz == 3_732_460`
      - `N == 138_584`
- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest tests/test_weights.py -v`. Expected: FAIL (module not found).
- [ ] **Step 4: Implement `build_weights`, `save_weights`, `load_weights` in `flybrain/weights.py`.**
  - Group by `(pre, post)`, sum `syn_count × sign`, and build CSR from codes over the sorted union of IDs.
  - **Mixed-sign pairs:** a pair whose records have different nt_types gets the summed signed value. Document this in one line.
  - `save_weights` uses `scipy.sparse.save_npz` and writes the index with `root_id` and `primary_type` columns via `DataFrame.to_parquet`.
- [ ] **Step 5: Implement the CLI.** `scripts/build_brain_weights.py` follows the style of `scripts/build_connectome.py` (`PROJECT_ROOT`, raises `FileNotFoundError`) and calls `build_weights` + `save_weights`. It prints N, nnz and the absolute total.
- [ ] **Step 6:** Run `.venv/Scripts/python -m pytest tests/test_weights.py -v`. Expected: 4 passed, 1 deselected.
- [ ] **Step 7:** Run the CLI first, then the slow test:
  1. `.venv/Scripts/python scripts/build_brain_weights.py` writes `data/processed/brain_weights.npz` and `neuron_index.parquet`.
  2. `.venv/Scripts/python -m pytest tests/test_weights.py -m slow -v`. Expected: PASS.
- [ ] **Step 8:** Regenerate the lock file and commit: `chore: add weight builder and project setup`.

### Task 2: Channel config + loader

**Files:**
- Create: `config/channels.yaml`, `flybrain/channels.py`, `tests/test_channels.py`, `tests/fixtures/channels_tiny.yaml`
- Modify: `flybrain/models.py`

**Interfaces:**
- Consumes: `Weights.index_of` (Task 1).
- Produces, in `models.py`:
  - `Channel(id: str, label: str, emoji: str, example: str, meaning: str, root_ids: list[int], rates_hz: dict[str, float], citation: str, note: str | None)`
  - `Behavior(id: str, label: str, region: str, readout: list[dict], threshold_hz: float, glow_full_hz: float, citation: str)`
    - Each `readout` item is `{"name": str, "root_ids": list[int]}`.
    - `region` is one of `proboscis | antennae | wings`. The UI maps `antennae` → antennae + front legs and `wings` → wings + legs.
  - `Config(channels: dict[str, Channel], behaviors: dict[str, Behavior], disabled: dict[str, str])` — `disabled` maps id → reason.
- Produces, in `channels.py`: `load_config(path: Path, index_of: dict[int, int]) -> Config`.
  - Any channel or behavior with an empty ID list, or any ID missing from `index_of`, moves to `disabled` and a warning is logged.
  - A malformed YAML file (missing required key) raises `ValueError` naming the entry.

- [ ] **Step 1: Write failing tests** using `channels_tiny.yaml` and a fake `index_of = {1: 0, 2: 1}`:
  - `test_loads_valid_channel`: channel with `root_ids [1, 2]` is in `config.channels`.
  - `test_missing_id_disables`: channel with id 999 is in `config.disabled`, and `"999"` appears in the reason.
  - `test_empty_ids_disable`
  - `test_bad_yaml_raises`: a channel without `rates_hz` raises `ValueError`.
  - `test_real_config_loads` (unmarked; it uses only the index parquet): loads `config/channels.yaml` against the real index. It is `skipif` when the parquet is absent. Asserts `sugar`, `bitter`, `feeding` are enabled.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_channels.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `load_config`.**
- [ ] **Step 4: Populate `config/channels.yaml`** with the 5 channels and 3 behaviors from spec §3.
  - **ID sources:**
    - Sugar/water/bitter GRN, Johnston's organ, MN9 (plus the paper's other feeding motor neurons) and aDN1 root IDs come from the Shiu et al. repository's v783 lists and notebooks.
    - LPLC2 and LC4 IDs come from rows of `data/raw/consolidated_cell_types.csv.gz` whose `primary_type` equals `LPLC2` or `LC4`.
    - Giant Fiber comes from the `primary_type` for DNp01 / Giant Fiber in the same file.
  - Each entry's `citation` names the exact source file or query.
  - `looming.note` uses the exact looming text from Global Constraints.
  - `rates_hz` is `{low: 50, med: 100, high: 200}`. `threshold_hz: 5`, `glow_full_hz: 50`.
  - Any ID list that cannot be sourced is left empty, so the loader disables it as the spec requires.
- [ ] **Step 5:** Run `.venv/Scripts/python -m pytest tests/test_channels.py -v`. Expected: 5 passed. Also print `config.disabled` and note it in the commit message.
- [ ] **Step 6:** Commit `feat: add channel config and loader`.

### Task 3: Brain simulator

**Files:**
- Create: `flybrain/brain.py`, `tests/test_brain.py`
- Modify: `flybrain/models.py`

**Interfaces:**
- Consumes: `Weights` (Task 1).
- Produces:
  - `models.SimSettings(trials: int = 10, sim_ms: float = 1000.0, dt_ms: float = 0.1, seed: int = 0, deadline_s: float = 60.0)`
  - `models.FiringRates(mean_hz: np.ndarray, std_hz: np.ndarray)` — both length `N`.
  - `brain.simulate(weights: Weights, inputs: dict[int, float], settings: SimSettings) -> FiringRates`
    - `inputs` maps a row index to a Poisson rate in Hz.
    - Raises `brain.SimulationTimeout` when wall time exceeds `deadline_s`.
  - `brain.PARAMS` — dict of the LIF constants from Global Constraints plus `w_poisson_mv`.

- [ ] **Step 1: Verify the model against the Shiu et al. repository (the Brian2 model file) and write `PARAMS`.**
  - Check the equations and the Poisson-input weight. The repo uses a Poisson weight factor (`f_poi`) relative to `w_syn`.
  - Copy the exact values. Comment any value that differs from the spec, citing the repo file.
- [ ] **Step 2: Write failing tests** on toy `Weights` built directly (not from CSV):
  - `test_no_input_no_spikes`: 3 neurons with no inputs → all `mean_hz == 0`.
  - `test_excitatory_chain`: A→B→C with weight large enough to cross threshold on each spike, A driven at 200 Hz. Assert B and C have `mean_hz > 0`. Also run once with A undriven (B and C stay at 0) to confirm the activity comes through the chain.
  - `test_inhibition_silences`: D driven at 200 Hz excites E; inhibitory I (driven at 200 Hz) → E with a strong negative weight. E's rate with I driven is < 50% of E's rate without I.
  - `test_deterministic`: same seed → identical arrays.
  - `test_timeout`: `deadline_s=0` raises `SimulationTimeout`.
- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest tests/test_brain.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `simulate`.** State arrays are float32, shaped `[N, T]`. Algorithm per step `k`, matching the repo's equation form once verified:

  ```
  g += buf[k % D]; buf[k % D] = 0              # delayed synaptic input arrives (D = 18)
  g[stim] += w_poisson * (rng.random(...) < rate*dt)
  v += dt * (g - (v - v_rest)) / tau_m   where refractory == 0
  g -= dt * g / tau_syn
  spk = v >= v_th; v[spk] = v_reset; refractory[spk] = ref_steps; refractory -= 1 (floor 0)
  rows = neurons with any spike; buf[k % D] += w_syn * (W[rows].T @ spk[rows])   # arrives D steps later
  counts += spk
  ```

  - The rate is `counts / (sim_ms / 1000)`; `mean_hz` and `std_hz` are taken across trials.
  - Check the deadline every 500 steps.
- [ ] **Step 5:** Run `.venv/Scripts/python -m pytest tests/test_brain.py -v`. Expected: 5 passed.
- [ ] **Step 6:** Commit `feat: add LIF brain simulator`.

### Task 4: Paper check (gate)

**Files:**
- Create: `tests/test_paper_check.py`, `flybrain/stimulus.py`

**Interfaces:**
- Consumes: `load_weights`, `load_config`, `simulate`.
- Produces: `stimulus.plan_to_inputs(plan: StimulusPlan, config: Config, index_of: dict[int, int]) -> dict[int, float]` — channel IDs → row indices at the channel's intensity rate.
  - `models.StimulusPlan(channels: list[tuple[str, str]], unmapped: str | None)` holds (id, intensity) pairs.

- [ ] **Step 1: Write the tests** in `tests/test_paper_check.py`, all `@pytest.mark.slow`, with a module-scoped fixture that loads the real weights and config.
  - `test_plan_to_inputs` (unmarked, toy config): maps IDs to rows at the right rates.
  - `test_sugar_drives_mn9`: sugar high → mean MN9 rate > baseline + 10 Hz.
  - `test_bitter_suppresses_feeding`: sugar high + bitter high → MN9 rate < sugar-only MN9 rate.
  - `test_antenna_touch_drives_adn1`: antenna_touch high → aDN1 > baseline + 10 Hz.
  - `test_looming_reports` (informational): runs looming and records the Giant Fiber rate with `print`. It never fails (spec success criterion 4).
  - `test_speed`: one uncached run of sugar high at default settings takes < 10 s. On failure, the message tells you to lower `trials` or `sim_ms` in `SimSettings` defaults.
- [ ] **Step 2: Implement `plan_to_inputs`.**
- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest tests/test_paper_check.py -m slow -v -s`. Expected: all pass. Record the MN9, aDN1 and GF rates and the wall time in the commit message.
  - **If a biological check fails, STOP.** Fix the model or IDs (re-check Task 3 Step 1 and Task 2 Step 4) or report to the user. Do not continue to the UI on a failing gate.
  - If only the speed test fails, lower the defaults and re-run.
- [ ] **Step 4: Tune glow.** Set each behavior's `glow_full_hz` in YAML to its observed peak delta, rounded.
- [ ] **Step 5:** Commit `test: paper check reproduces published effects`.

### Task 5: Readout

**Files:**
- Create: `flybrain/readout.py`, `tests/test_readout.py`
- Modify: `flybrain/models.py`

**Interfaces:**
- Consumes: `FiringRates`, `Config`, `Weights`.
- Produces:
  - `models.Reading(behaviors: list[dict], top_neurons: list[dict])` with the exact dict keys from spec §2 "Data shapes".
  - `readout.read(rates: FiringRates, baseline: FiringRates, config: Config, weights: Weights, comparison: FiringRates | None = None) -> Reading`
    - **Behavior delta** = mean over readout neurons of (rate − baseline).
    - **State:**
      - `suppressed` if `comparison` is given and the readout mean is < the comparison mean − `threshold_hz`;
      - otherwise `up` if delta ≥ `threshold_hz`;
      - otherwise `none`.
    - **Glow:** `glow = clip(delta / glow_full_hz, 0, 1)` when up; when suppressed, `clip(drop / glow_full_hz, 0, 1)`.
    - **Top neurons:** the 10 with the largest |rate − baseline|, ties broken by `root_id`.

- [ ] **Step 1: Write failing tests** with hand-built rates over 12 neurons and a toy config:
  - `test_up_state_and_glow`: delta 25, full 50 → `state == "up"`, `glow == 0.5`.
  - `test_below_threshold_none`: delta 4 → `"none"`.
  - `test_suppressed`: comparison 40 Hz, current 10 Hz → `"suppressed"`.
  - `test_top_neurons_sorted_and_capped`: returns 10, sorted by |delta| descending, each with `cell_type`.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_readout.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `read`.**
- [ ] **Step 4:** Run the same command. Expected: 4 passed.
- [ ] **Step 5:** Commit `feat: add behavior readout`.

### Task 6: Translator

**Files:**
- Create: `flybrain/translator.py`, `tests/test_translator.py`

**Interfaces:**
- Consumes: `Config`, `StimulusPlan`.
- Produces:
  - `translator.translate(text: str, config: Config, client=None) -> StimulusPlan`
    - `client` defaults to `anthropic.Anthropic()`. Tests pass a fake with a `.messages.create(**kw)` method.
    - Raises `translator.TranslatorUnavailable` if there is no key or the API errors.
  - `translator.normalize(raw: dict, config: Config) -> StimulusPlan`
    - Drops unknown and disabled ids.
    - Dedupes, keeping the highest intensity (low < med < high).
    - If no channels remain and `unmapped` is empty, sets `unmapped = "no sensory channel for this"`.
    - If channels remain, sets `unmapped = None`.

- [ ] **Step 1: Write failing tests** with a fake client returning a canned `tool_use` block:
  - `test_maps_to_channel`: tool input `{"channels":[{"id":"sugar","intensity":"high"}],"unmapped":null}` → `[("sugar","high")]`.
  - `test_unknown_id_dropped_to_unmapped`: `{"id":"telepathy"}` → `channels == []` and `unmapped` set.
  - `test_disabled_channel_dropped` (Review Focus 4)
  - `test_dedupe_keeps_highest` (Review Focus 2): sugar low + sugar high → `[("sugar","high")]`.
  - `test_channels_override_unmapped` (Review Focus 2)
  - `test_retry_then_unmapped`: the fake returns invalid JSON twice; it is called exactly 2 times, then the result is unmapped.
  - `test_no_key_raises`: with `ANTHROPIC_API_KEY` unset and no client → `TranslatorUnavailable`.
  - `@pytest.mark.live test_live_examples`: about 10 cases, including:
    - `"here's some sugar water"` ⊇ {sugar, water}
    - `"นี่น้ำตาล 🍬"` ⊇ {sugar} (Review Focus 1)
    - `"yuck, bitter coffee"` ⊇ {bitter}
    - `"I'm blowing on your antenna"` ⊇ {antenna_touch}
    - `"a giant shadow is coming!"` ⊇ {looming}
    - `"how do you feel?"` → unmapped
    - `"what's your name?"` → unmapped
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_translator.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Tool:** one tool, `report_stimuli`.
    - `input_schema` has `channels` (array of `{id: enum[enabled ids], intensity: enum[low, med, high]}`) and `unmapped` (string|null).
    - Call with `tool_choice={"type":"tool","name":"report_stimuli"}` and `max_tokens=500`.
  - **System prompt:** lists each enabled channel's `id`, `label` and `meaning`. It states the spec §5 rules:
    - map only to listed channels;
    - choose an intensity;
    - otherwise set a short `unmapped` reason naming the closest channels;
    - the message may be in any language.
- [ ] **Step 4:** Run the same command. Expected: 7 passed, 1 deselected. Then, if a key is available, run `-m live -v`. Expected: pass.
- [ ] **Step 5:** Commit `feat: add Claude stimulus translator`.

### Task 7: Service

**Files:**
- Create: `flybrain/service.py`, `tests/test_service.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `service.FlyService(weights: Weights, config: Config, settings: SimSettings, translate_fn=translator.translate, simulate_fn=brain.simulate)`
    - The baseline is computed in `__init__` by `simulate_fn(weights, {}, settings)`.
  - `FlyService.talk(message: str) -> dict`
  - `FlyService.stimulate(channels: list[tuple[str, str]]) -> dict`
    - Both return `{translation, reading, sim_info, citations, notes, error}`, exactly as in spec §2 API. `translation` is `{"channels": [{"id", "intensity"}], "unmapped"}`.
  - `FlyService.queue_position() -> int` — the number of requests waiting on the lock.
  - Behavior:
    - **Cache:** an LRU of 64, keyed by the sorted tuple of (id, intensity).
    - **Locking:** `threading.Lock` around simulation.
    - **Suppression comparison:** run when the plan has bitter plus at least one of sugar/water. It simulates the plan without bitter and passes the result as `comparison`.
    - **Errors:**
      - `TranslatorUnavailable` → `error = "translator unavailable"`.
      - `SimulationTimeout` / other exceptions → `error = f"simulation failed: {reason}"`.
      - The lock is always released.
    - **sim_info:** `{trials, sim_ms, wall_s, cached}`.
    - **citations and notes** are collected from the channels used.

- [ ] **Step 1: Write failing tests** with a stub `simulate_fn` (returns fixed rates and counts calls) and a stub `translate_fn`:
  - `test_unmapped_skips_simulation`: zero sim calls after the baseline.
  - `test_cache_hit` (Review Focus 5): the same message twice → one sim call, second `sim_info.cached is True`, readings equal.
  - `test_bitter_triggers_comparison_run`: sugar + bitter → 2 sim calls.
  - `test_translator_unavailable_error`
  - `test_sim_failure_releases_lock`: the stub raises once; the next call succeeds.
  - `test_concurrent_requests_serialized` (Review Focus 3):
    - Two threads call `stimulate` with different plans while the stub sleeps 0.2 s and records overlapping entry.
    - Assert there was no overlap and each result matches its own plan.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_service.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `FlyService`.**
- [ ] **Step 4:** Run the same command. Expected: 6 passed.
- [ ] **Step 5:** Commit `feat: add fly service with cache and queue`.

### Task 8: API

**Files:**
- Create: `flybrain/api.py`, `tests/test_api.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `FlyService`, `load_weights`, `load_config`.
- Produces:
  - `api.create_app(service: FlyService | None = None) -> FastAPI`
    - When `service` is None, it loads the real files at startup.
    - If the weights or index are missing, it raises `SystemExit` with the message `"Missing brain weights. Run: .venv/Scripts/python scripts/build_brain_weights.py"`.
  - Routes:
    - `GET /api/channels` → `[{id, label, emoji, example, note}]` for enabled channels.
    - `POST /api/talk {message}` → the `FlyService.talk` dict.
    - `POST /api/stimulate {channels: [{id, intensity}]}` → the `FlyService.stimulate` dict.
    - `GET /` serves `web/` (StaticFiles, `html=True`).
  - Pydantic validation: `message` is 1–500 characters after strip → otherwise 422. `intensity` is in {low, med, high}.
  - Run with: `.venv/Scripts/python -m uvicorn flybrain.api:create_app --factory --port 8000`

- [ ] **Step 1: Write failing tests** using `fastapi.testclient.TestClient` with a stub service:
  - `test_channels_lists_enabled`
  - `test_talk_ok`
  - `test_talk_empty_422`
  - `test_talk_501_chars_422`
  - `test_talk_500_thai_chars_ok` (Review Focus 1): `"น" * 500` → 200.
  - `test_stimulate_bad_intensity_422`
  - `test_missing_weights_exits`
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_api.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Update the README.** Add a "Run it" section: build weights → set `ANTHROPIC_API_KEY` → uvicorn command → open `http://localhost:8000`. Add the attribution/license line.
- [ ] **Step 5:** Run `.venv/Scripts/python -m pytest -v`. Expected: all default tests pass.
- [ ] **Step 6:** Commit `feat: add FastAPI app`.

### Task 9: Frontend (layout C)

**Files:**
- Create: `web/index.html`, `web/app.js`, `web/style.css`

**Interfaces:**
- Consumes: the API from Task 8. The response shape is spec §2.
- Produces: no code interfaces; the page itself.

- [ ] **Step 1: Pick the visual direction.** Invoke the `ui-ux-pro-max` skill to choose a palette and type pairing for a calm science-demo chat. Use CSS custom properties with light and dark themes. Requirements:
  - works at phone width;
  - visible focus states;
  - honours `prefers-reduced-motion`, which disables the grooming animation.
- [ ] **Step 2: Build `index.html`.**
  - A chat thread `<main>` and a form with a `<textarea maxlength="500">` and a send button.
  - A row of channel chips loaded from `/api/channels`. Clicking a chip calls `/api/stimulate` with `med`.
  - The footer uses the exact text from Global Constraints.
  - A `<template id="fly">` holds the inline SVG with groups `#proboscis`, `#antennae`, `#front-legs`, `#wings`, `#legs`.
- [ ] **Step 3: Implement `app.js`.**
  - `renderCard(response)` clones the fly and applies region classes:
    - `region-up` with `--glow` set to `glow`
    - `region-suppressed`
    - `region-none`
  - **Region mapping:** `proboscis` → `#proboscis`; `antennae` → `#antennae` + `#front-legs`; `wings` → `#wings` + `#legs`.
  - Below the fly it renders, in order:
    1. translation chips labelled "AI translation";
    2. the behavior line `"<label> · <name> <rate> ± <std> Hz (baseline <b>)"`;
    3. `<details>` with the top neurons table, sim_info, citations and notes.
  - **Card states:**
    - **Thinking:** shown on send, with "simulating 138,584 neurons…".
    - **Can't sense:** when `reading == null && translation.unmapped` — the reason plus the channels' `example` strings as clickable prompts.
    - **Nothing happened:** when every behavior is `none` — "no behavior crossed the threshold".
    - **Error:** when `error` is set — the reason plus a pointer to the chips.
  - Mirror the 1–500 character check before sending.
- [ ] **Step 4: Style `style.css`.**
  - States: `.region-up` uses green with `opacity: calc(.35 + .65 * var(--glow))`; `.region-suppressed` is red with a ✕ marker; `.region-none` is grey.
  - Pose transforms: the proboscis extends when up, wings raise when up, and the antennae get a rubbing keyframe.
- [ ] **Step 5: Manual browser pass.**
  - Start the server (Task 8 command) and open it in the browser pane.
  - Check each case in turn:
    1. "here's some sugar water" → feeding glows;
    2. "sugar with bitter coffee" → proboscis suppressed;
    3. "touching your antenna" → grooming;
    4. "a shadow is coming" → escape or honest none, with the shortcut note;
    5. "how do you feel?" → can't sense, with clickable examples;
    6. the same message twice → `cached` in details;
    7. stop the network / unset the key → error card, and the chips still work;
    8. phone width (375 px) → no horizontal scroll.
  - Take a screenshot of states 1, 2 and 5 for the user.
- [ ] **Step 6:** Commit `feat: add chat page with fly illustration`.

---

## Self-review notes

- **Spec coverage:**

  | Spec section | Covered by |
  |---|---|
  | §1 success criteria | Task 4 (1–4, 7), Task 6 (5), Task 9 (6) |
  | §2 units | Tasks 1–9 |
  | §3 rules | Task 2 (IDs, check, intensity, shortcut note), Task 7 (suppression run) |
  | §4 | Tasks 3, 7 |
  | §5 | Task 6 |
  | §6 | Task 9 |
  | §7 | Tasks 6, 7, 8 |
  | §8 tests 1–9 | Tasks 1, 1 (slow), 3, 4, 6, 6 (live), 5, 8, 9 |
  | §9 | nothing built |

- **Engine deviation:** the spec says PyTorch; this plan uses scipy (see Global Constraints). It must be confirmed by the user before Task 3.
