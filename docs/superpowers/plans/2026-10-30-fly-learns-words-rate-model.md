# Fly Learns Words — Rate Model (Option 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the spiking simulation in Lab runs with a connectome-wired firing-rate model of the memory centre. Calibrate it on untrained flies only, and run the validation gate once. If it passes, finish the Obsidian vault, the Lab API and the Lab page.

**Architecture:**
- **R1:** `flybrain/rate_mb.py` implements the same `simulate(weights, inputs, settings) -> FiringRates` interface the protocol already injects, so protocol, plasticity, memory, T-maze and readout code are reused unchanged.
- **R2:** calibrate on naive flies, commit, then run the gate once.
- **Tasks 6–8:** continue from the original plan (`docs/superpowers/plans/2026-10-30-fly-learns-words.md`) with the amendments listed below.

**Tech Stack:** Python 3.14, numpy, scipy.sparse, PyYAML, FastAPI, pytest; plain HTML/CSS/JS.

**Spec:** `docs/superpowers/specs/2026-10-27-fly-learns-words-design.md`. §16 governs and overrides earlier sections where they conflict; §14 and §15 still apply where §16 doesn't override them.

## Global Constraints

- **Circuit:** the §14 sub-circuit built by `mb_circuit.build_mb_circuit`.
- **PN→KC:** connectome counts, normalised so each KC's input weights sum to 1.
- **KC→MBON:** connections present in v783 start at one equal `w0`.
- **Rates:**
  - PN = 1 + ξ for the word's 3 glomeruli, 0 otherwise (ξ ~ N(0, `noise_sd`), per fly);
  - KC = `max(0, h − θ − g_APL·mean(KC))`, by fixed-point iteration with an iteration cap; hitting the cap is an error;
  - MBON = `max(0, b + Σ w_eff·r_KC)`;
  - DANs are taken from the inputs (the taught group at `dan_rate_hz`, others 0).
- **Natural mode** is unavailable in the rate model. The API rejects it with 422 "natural mode is not available in the rate model", and the UI hides it.
- **Readout:** §15 (dopamine-identity signs, plain signed sum, expected-PI gate).
- **Pre-registered calibration (naive only, committed before any training run):**
  1. θ and g_APL → 5–10% of KCs active for the 5 gate words;
  2. b → naive MBON mean ≈ 12 Hz;
  3. w0 → an untrained odor raises the mean MBON rate by ≈ 50% over baseline;
  4. noise_sd = 0.1;
  5. β → the largest value with naive expected |PI| < 0.15 for the 5 pre-set pairs.
- **Fixed:** η 0.5, ε 0.2, floor 0.05, test_trials 100.
- **Gate:** §14 thresholds, run once. On any failure: stop, append the results to `docs/superpowers/findings/2026-10-30-fly-learns-words-findings.md`, and report BLOCKED. Assertions are never loosened.
- **Label (exact, UI and experiment notes):** "Connectome-wired rate model of the fly's memory centre — wiring from FlyWire v783; starting KC→MBON strengths assumed equal; firing-rate dynamics, not spikes."
- **Chat:** chat simulations stay on the whole-brain spiking model, unchanged.
- **Commands and commits:** `.venv/Scripts/python -m pytest …`. Commit with explicit `git add` paths; never stage `.gitignore`, `data/`, `fruitflyVault/` or `.superpowers/`. Trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **KC iteration doesn't converge** (e.g. a large g_APL). A clear `RuntimeError` is raised, never a hang or silent garbage. Test in R1.
2. **A word activates no KCs** (θ too high). MBONs sit at baseline, the PI is 0 and nothing crashes. Test in R1.
3. **Same seed** gives an identical result; a different seed gives a different per-fly noise draw. Test in R1.
4. **A natural-mode request reaches the Lab API.** It returns 422 with the exact message, and no job starts. Test in Task 7.
5. **Spiking-only parameters** (`mbon_background_hz`, `odor_rate_hz`) are present in the inputs. The rate model ignores MBON-row and odor-rate magnitudes in a documented way: a PN is active if it has any input > 0. Test in R1.

---

### Task R1: Rate model of the memory centre

**Files:** Create `flybrain/rate_mb.py`, `tests/test_rate_mb.py`. Modify `config/memory.yaml` by adding a `rate:` block with keys `theta`, `g_apl`, `b_hz`, `w0`, `noise_sd`, `max_iter`, `tol`, using placeholder values that R2 calibrates.

**Interfaces:**
- **Consumes:**
  - `Weights` (the sub-circuit from `mb_circuit.build_mb_circuit`);
  - `MemoryConfig` (`kc_rows`, `mbon_rows`, `pam_rows`, `ppl1_rows`, `syn_pos`, `pn_rows`, `params`);
  - `FiringRates(mean_hz, std_hz, trial_hz)`, `SimSettings`.
- **Produces:**
  - `rate_base(weights: Weights, mcfg) -> Weights`: a copy where `matrix.data[syn_pos] = rate.w0` (choice A), with everything else unchanged.
  - `RateParams` dataclass loaded from YAML `rate:`, and `load_rate_params(path: Path) -> RateParams`.
  - `rate_simulator(mcfg, rp: RateParams) -> Callable[[Weights, dict[int, float], SimSettings], FiringRates]`. It returns `simulate(weights, inputs, settings)` with the same signature as `brain.simulate`, and is what the protocol and LabService inject.
  - `mean_hz`, `std_hz` and `trial_hz` (shape `[N, settings.trials]`) are in Hz:
    - KC rows: `r_KC × kc_scale_hz`, where `kc_scale_hz` is YAML `rate.kc_scale_hz`, default 10;
    - MBON rows: Hz;
    - DAN rows: their input rates;
    - PN rows: `r_PN × 100`;
    - all other rows: 0.
  - **Set `params.kc_threshold_hz: 0.001` in YAML** (rate mode), so plasticity's "KC active" means `r_KC > 0`. Comment the change.

- [ ] **Step 1: Write failing tests** (toy circuit: 4 PNs in 2 glomeruli, 6 KCs, 2 MBONs, 1 APL, 1 PAM, 1 PPL1, built as a CSR):
  - `test_pn_drive_only_word_glomeruli`: inputs on glomerulus-A PN rows give PN rates > 0 only for those rows.
  - `test_kc_sparsity_controlled_by_theta`: raising θ lowers the count of active KCs, monotonically.
  - `test_apl_reduces_activity`: g_APL > 0 gives fewer or weaker KCs than g_APL = 0.
  - `test_mbon_baseline_without_odor`: with no odor input, every MBON trial rate equals `b_hz` (noise only enters through the PNs).
  - `test_equal_initial_strength`: `rate_base` sets every `syn_pos` value to w0 and leaves the other data unchanged.
  - `test_no_kc_active_gives_baseline` (Review Focus 2).
  - `test_nonconvergence_raises` (Review Focus 1): `max_iter = 1` with a large g_APL raises `RuntimeError`.
  - `test_seeded_determinism` (Review Focus 3).
  - `test_ignores_mbon_inputs_and_rate_magnitude` (Review Focus 5): odor at 300 vs 50 Hz gives an identical result; an MBON-row input changes nothing.
  - `test_dan_rates_passthrough`: the PAM row input of 200 Hz appears in `mean_hz`.
  - `test_protocol_runs_with_rate_model`: `run_protocol` (appetitive, toy) completes with the `rate_simulator` injected and returns `updated` factors < 1 on synapses from active KCs to MBONs in the PAM compartment.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_rate_mb.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Per trial t: `r_PN = (1 + ξ_t)` on rows with input > 0, otherwise 0, with ξ drawn from `default_rng(settings.seed)` once per trial per PN.
  - `h = W_PN→KC^T r_PN`, with PN→KC normalised by each KC's total PN input count.
  - KC fixed point: start from `max(0, h − θ)`; iterate `r = max(0, h − θ − g_APL·mean(r))` until `max|Δ| < tol`, or raise.
  - MBONs: `b + W_KC→MBON^T r_KC` (using the current `weights` matrix, so memory factors apply), then clipped at 0.
- [ ] **Step 4:** Run again, then the full default suite. Expected: all pass.
- [ ] **Step 5:** Commit `feat: connectome-wired rate model of the memory centre`.

### Task R2: Naive-only calibration, then the gate (once)

**Files:** Modify `scripts/calibrate_memory.py` (add `--rate` mode), `config/memory.yaml` (`rate:` values and `params.beta`), `tests/test_learning_gate.py` (fixture uses `rate_base` + `rate_simulator`; the natural-mode test becomes a skip with reason "natural mode unavailable in rate model (spec §16)").

- [ ] **Step 1: Calibrate on naive flies only** (real MB circuit, 5 gate words, 5 gate naive pairs, seed 0), in order:
  1. θ and g_APL: grid search for 5–10% active KCs on all 5 words; choose the lowest g_APL that achieves it.
  2. b_hz: the naive MBON mean with no odor equals 12 Hz.
  3. w0: an untrained odor raises the mean MBON rate by 40–60% over b. Choose the value nearest 50%.
  4. noise_sd: 0.1, fixed.
  5. β: the largest β with naive expected |PI| < 0.15 on all 5 pairs.

  **No training run may happen in this step.**
- [ ] **Step 2:** Write the values into YAML with a dated comment summarising the sweep, then commit `chore: pre-registered naive calibration of the rate model`.
- [ ] **Step 3:** Update the gate fixture, then run `.venv/Scripts/python -m pytest tests/test_learning_gate.py -m slow -v -s` **once**. Record the full output.
- [ ] **Step 4a — pass:** run the full default suite and commit `test: rate-model validation gate passes`, with the gate numbers in the body.
- [ ] **Step 4b — fail:** change nothing. Append the results to the findings document, commit `docs: rate-model gate results`, and report BLOCKED.

### Tasks 6–8: from the original plan, with these amendments

Execute Tasks 6, 7 and 8 of `docs/superpowers/plans/2026-10-30-fly-learns-words.md` as written, plus these changes:

- **Task 6 (vault):** every experiment note includes the exact §16 label line. Its params frontmatter includes the `rate:` values.
- **Task 7 (lab service + API):**
  - `LabService` is built with `base = rate_base(build_mb_circuit(full_weights, …), mcfg)` and `simulate_fn = rate_simulator(mcfg, rp)`, constructed once at app startup.
  - `/api/lab/run` with `mode: "natural"` returns 422 "natural mode is not available in the rate model" (Review Focus 4; add `test_lab_run_natural_mode_422`).
  - Lab jobs still serialize with chat through `FlyService.run_exclusive`. That isn't strictly needed for the fast rate model, but it is kept so there is one locking rule.
- **Task 8 (Lab page):**
  - Hide the optogenetic/natural toggle; the mode is always optogenetic.
  - Show the exact §16 label in place of the earlier model-notice text.
  - The trial strip doesn't need ⚠ weak-dopamine handling (it can't occur), but keep rendering any flag the server sends.

## Self-review notes

- **Spec coverage:**

  | §16 item | Covered by |
  |---|---|
  | Model | R1 |
  | Pre-registration | R2 Steps 1–2 |
  | Label | Tasks 6 and 8 |
  | Gate once | R2 Step 3 |
  | Stop rule | R2 Step 4b |
  | Natural mode hidden | Tasks 7 and 8 |
  | Chat unchanged | nothing in this plan touches `brain.simulate` or `FlyService.talk` |

- **Interface consistency:** `rate_simulator` returns a callable with `brain.simulate`'s exact signature, so `run_protocol`/`test_preference` (`simulate_fn`) and `LabService(simulate_fn=…)` need no changes.
