# The Fly Learns Words — Design

- **Date:** 2026-10-27
- **Status:** Approved; **amended 2026-10-30, see §14** (memory-centre circuit), which overrides earlier sections where they conflict
- **Builds on:** `docs/superpowers/specs/2026-10-27-talk-with-fruit-fly-design.md` (the existing chat app)
- **Data:** FlyWire FAFB v783 (CC BY-NC 4.0), already processed in `data/processed/`

## 1. Goal

Let the simulated fly learn human words the way a real fly learns odors. A word is presented as an odor, paired with reward or punishment, and learned through dopamine-gated plasticity in the mushroom body. The result is measured with a simulated T-maze, exactly as in fly-lab experiments. The fly's memory lives in an Obsidian vault that the user can read and edit.

The fly does not understand language. Each word means only what training made it predict. Spelling is irrelevant, and the page says so.

### Agreed decisions

| Topic | Decision |
|---|---|
| Purpose | Reproduce real fly learning experiments (conditioning, extinction, discrimination) |
| Model | Approach A: the existing whole-brain LIF simulation, with learnable KC→MBON synapses |
| Teaching signal | Direct dopamine-neuron activation (optogenetic style) by default; natural sugar/bitter mode labelled experimental |
| Vault | Lab notebook plus the fly's live memory; editing notes changes the fly |
| Interaction | Lab page (step-by-step, animated T-maze), plus the chat shows learned words |
| Scientific status | Plasticity is a model extension beyond Shiu et al. 2024 and is labelled as such in the UI and in notes |

### Success criteria

1. A word activates 5–10% of Kenyon cells (a sparse code).
2. Naive flies show |PI| < 0.15 between random words.
3. 6 appetitive pairings give PI > +0.2; 6 aversive pairings give PI < −0.2.
4. Extinction reduces |PI| after aversive training.
5. Training one word moves the PI of an unrelated word (no shared glomeruli) by less than 0.1.
6. Deleting a word's note makes the fly forget that word, and the memory is recoverable from `Archive/`.
7. Setting `memory_scale` in a note changes the next test's result without restarting the app.
8. One training trial takes under about 5 s on the laptop CPU.

## 2. Circuit (all from the v783 connectome)

| Part | Cell types (`primary_type`) | Count |
|---|---|---|
| Olfactory receptor neurons | `ORN_*` (53 glomeruli) | 2,278 |
| Projection neurons | `*PN` (uniglomerular) | ~690 |
| Kenyon cells | `KC*` | 5,177 |
| MB output neurons | `MBON*` | 96 |
| Reward dopamine neurons | `PAM*` | 303 |
| Punishment dopamine neurons | `PPL101`–`PPL108` | 16 |
| APL, DPM | `APL`, `DPM` | 2 + 2 |

Wiring between these cells is the existing connectome; nothing is added. The **compartment** of each MBON is defined by data: the set of dopamine neurons with synapses onto that MBON.

## 3. Architecture

```
web/lab.html (step-by-step)        web/index.html (chat)
   │ /api/lab/*                         │ /api/talk, /api/stimulate (+ learned-word lines)
   ▼                                    ▼
FastAPI ── LabService ──────────── FlyService (existing)
   ├─ odor        word → glomeruli → ORN inputs              (pure)
   ├─ plasticity  KC/DAN rates + factors → new factors       (pure)
   ├─ tmaze       drive(A), drive(B), seed → PI ± SE         (pure)
   ├─ protocol    runs trials via brain.simulate             (needs simulate_fn)
   └─ memory/vault  per-word factors + notes ⇄ fruitflyVault/
config/memory.yaml
```

### Units

| Unit | Path | Responsibility |
|---|---|---|
| Memory config | `config/memory.yaml` | Glomerulus pool and exclusions (with reasons); odor rate; KC firing threshold; DAN groups (reward = PAM, punishment = PPL1) and stimulation rate; MBON approach/avoid sign table with citations; η, ε, floor, β; natural-mode channel mapping |
| Config loader | `flybrain/memory_config.py` | Parse and validate `memory.yaml` against the neuron index; resolve cell types to row indices; build the MBON→compartment-DAN map from the weights |
| Odor coding | `flybrain/odor.py` | `normalize_word(s) -> str`; `odor_code(word) -> list[str]` (3 glomeruli, stable hash); `odor_inputs(word, cfg) -> dict[int, float]` |
| Plasticity | `flybrain/plasticity.py` | `learn(factors, kc_rates, dan_rates, cfg) -> factors` and `extinguish(factors, kc_rates, cfg) -> factors`, both pure over KC→MBON synapses |
| Memory | `flybrain/memory.py` | `WordMemory(word, factors: sparse, scale)`; `effective_weights(base, memories) -> Weights` (product of scaled factors, floored, KC→MBON only) |
| T-maze | `flybrain/tmaze.py` | `drive(rates, cfg) -> float[trials]`; `preference(drive_a, drive_b, beta, seed) -> (pi, se, choices)` |
| Protocol | `flybrain/protocol.py` | Presets and custom runs; orders trials; calls `simulate_fn`; applies learning; returns a trial log and the result. Fresh-fly mode ignores the vault |
| Vault | `flybrain/vault.py` | Read and write `Fly.md`, `Words/*.md`, `Experiments/*.md`, `Memory/*.npz`; archive; atomic writes; warnings list |
| Lab service | `flybrain/lab.py` | Background job runner (one at a time, shares the simulation lock with `FlyService`); learned-word cache for chat |
| API | `flybrain/api.py` (extend) | `/api/lab/*` routes; learned-word lines in chat responses |
| Lab page | `web/lab.html`, `web/lab.js` (+ shared `style.css`) | Three-step flow, trial strip, animated T-maze, memory panel |
| Engine | `flybrain/brain.py` (small change) | `simulate` accepts a `Weights` built by `effective_weights`; no change to dynamics |

## 4. Word → odor

- **`normalize_word`:** Unicode NFC, lower-case, strip surrounding whitespace and punctuation. Valid if 1–30 characters remain (Thai allowed); otherwise HTTP 422.
- **Glomerulus pool:** every `ORN_<glomerulus>` type in the index, minus exclusions listed in YAML with reasons:
  - CO₂ glomerulus (innate avoidance);
  - cVA pheromone glomerulus;
  - thermo- and hygro-sensory glomeruli.
- **`odor_code`:** SHA-256 of the normalized word, used to deterministically choose 3 distinct glomeruli from the sorted pool. Codes never change across sessions for a fixed pool.
- **`odor_inputs`:** every ORN root ID of those glomeruli is driven at `odor_rate_hz`, a Poisson input in the same form as existing channels.
- **Calibration:**
  - `odor_rate_hz` is chosen during implementation so a word activates 5–10% of KCs, where active means `rate ≥ kc_threshold_hz`.
  - If no rate within 20–300 Hz achieves this, implementation stops and reports.
- **Overlap:** the Lab page warns when CS+ and CS− share a glomerulus.

## 5. Learning

One **training trial** is one `simulate` call of `trial_ms` (default 1000 ms) with odor inputs plus the teaching signal, on the current effective weights.

### Teaching signal

- **Optogenetic (default):** reward drives all PAM neurons and punishment drives all PPL1 neurons at `dan_rate_hz`.
- **Natural (experimental):**
  - Reward uses the existing `sugar` channel at high; punishment uses `bitter` at high.
  - Dopamine activity is whatever emerges. If the mean of the relevant DAN group is below `dan_min_hz`, the trial is flagged ⚠ in the log and the result.

### Rules

For every synapse KC i → MBON j, with factor fᵢⱼ (initially 1):

- **Pairing:**
  - Rule: `f ← max(floor, f · (1 − η · aᵢ · dⱼ))`.
  - `aᵢ = 1` if KC i fired at or above `kc_threshold_hz`, else 0.
  - `dⱼ = clip(mean rate of DANs presynaptic to MBON j / dan_ref_hz, 0, 1)`.
- **CS− and odor-alone trials:** no factor change.
- **Extinction trial** (odor alone in an extinction block): `f ← f + ε · aᵢ · (1 − f)`. This is a labelled simplification of real extinction, which forms a parallel memory.
- **Scope:** only KC→MBON synapses with positive base weight are ever modified.

η, ε, floor (0.05) and β live in YAML. η is calibrated so 6 appetitive pairings give PI in roughly +0.3…+0.6. Experiment notes record the values used.

### Per-word memory

- **Factors belong to the CS+ word** being trained, or being extinguished.
- **Effective weight:** `w_eff = w_base · max(floor, Π_words f_word^scale_word)`. This is a product, so it is independent of word order.
- **Forgetting:** removing a word removes exactly its contribution, and `scale = 0` is equivalent to no memory.
- **Storage:** `scipy.sparse` arrays over KC→MBON synapse indices, keyed by root IDs, so a mismatch with the connectome is detectable.

## 6. T-maze test

1. Simulate odor A alone, then odor B alone ("air" = no input), on the current effective weights, with `test_trials` = 10 trials. Each trial is one fly.
2. **Drive per fly:** `drive = Σ_j sign_j · rate_j` over MBONs with a known sign (+1 approach, −1 avoid, from YAML with citations). Unknown MBONs contribute 0 and are listed in the config docs.
3. **Choice per fly:** A with probability `sigmoid(β · (drive_A − drive_B))`, using a seeded RNG.
4. **PI:** `(n_A − n_B) / n`. SE is the binomial standard error, scaled to the PI range.
5. **β calibration:** naive random word pairs give |PI| < 0.15. This is checked by the validation gate.

## 7. Protocols

| Preset | Trials | Expected |
|---|---|---|
| Naive control | test CS+ vs CS− | PI ≈ 0 |
| Appetitive | n × (CS+ + reward, then CS− alone), then test CS+ vs CS− | PI > 0 |
| Aversive | the same, with punishment | PI < 0 |
| Extinction | Aversive training, then m × CS+ alone (extinction), then test | \|PI\| smaller than after training alone |
| Custom | user chooses CS+, optional CS−, reward/punishment, optogenetic/natural, n ∈ 1–12, m ∈ 0–12 | — |

Presets default to a **fresh fly** (empty memory, reproducible). "This fly's memory" starts from the vault and writes back on success. Defaults are n = 6 and m = 6.

**All-or-nothing:** factors and notes are written only after every trial and the test succeed. On any failure, memory is unchanged.

## 8. Vault

```
fruitflyVault/                      (FLYBRAIN_VAULT overrides the path)
  Fly.md                            hub: summary, links to all words and experiments
  Words/<word>.md                   one note per learned word
  Experiments/<YYYY-MM-DD HHMM> <Preset> — <CS+> vs <CS−>.md
  Memory/<slug>.npz                 per-word factors (slug = safe filename of the word)
  Archive/<timestamp>/…             forgotten words, reset flies
  Welcome.md                        user's own; never touched
```

**Word note frontmatter:**
- `word`, `glomeruli`, `valence` (approach/avoid/neutral), `pi_vs_air`, `pairings` {reward, punishment, extinction}, `first_learned`, `last_updated`, `memory_file`: written by the app.
- `memory_scale` (default 1.0, range 0–1): editable by the user.

The body contains plain text plus `[[links]]` to its experiments and `[[Fly]]`.

**Experiment note:**
- Frontmatter: protocol, words, signal, mode, n, m, η, ε, β, seeds, model notes, PI, SE, flagged trials.
- Body: a trial table, a one-line interpretation, and links to word notes.

**Sync rules:**
- The vault is the source of truth.
- The app re-reads changed files (by mtime) before every lab run and every chat memory lookup.
- Deleting `Words/x.md` moves `Memory/x.npz` to `Archive/` on the next sync, and the word is forgotten.
- App-written fields edited by the user are restored on the next write, and the memory panel notes the restoration.
- Experiment notes never affect memory.
- Writes go to a temp file and are then renamed (atomic).
- A malformed note, an unreadable `.npz`, or an `.npz` whose synapse keys don't match the current KC→MBON set is skipped, and its warning shows in the memory panel.
- **Reset fly** moves `Words/`, `Memory/` and `Fly.md` into `Archive/<timestamp>/`. Nothing is hard-deleted.

## 9. Lab page and API

**`web/lab.html`** is linked from the chat header ("🧪 Lab"). It is plain HTML, CSS and JS, with the same tokens as the chat page.

- **Step ① Experiment:** cards for the five protocols, each with one sentence on what real flies do. Toggle: fresh fly (default) or this fly's memory.
- **Step ② Words:** CS+ and CS− inputs with live glomerulus chips (`GET /api/lab/odor`) and an overlap warning. Custom options appear here. A tooltip explains that spelling means nothing to the fly.
- **Step ③ Run:**
  - A trial strip fills in from job polling; natural-mode trials with low dopamine show ⚠.
  - On completion, 10 dots move into the T-maze arms, followed by "PI ±SE" and a one-line interpretation.
  - Below that: "Saved to vault" and "Memory updated" lines.
  - The animation is skipped under `prefers-reduced-motion`.
- **Memory panel** (collapsible; stacked on phones): learned words with valence, PI and `memory_scale`; vault warnings; a Reset fly button with confirmation.
- **Model notice:** a short line states that learning is a model extension beyond the published connectome model.

**API**
- `POST /api/lab/run` with `{preset, cs_plus, cs_minus?, signal?, mode?, pairings?, extinction?, fly: "fresh"|"memory"}` returns `{job_id}`. It returns 422 on invalid input and 409 if `cs_plus == cs_minus`.
- `GET /api/lab/jobs/{job_id}` returns `{state: queued|running|done|failed, trials: [...], result?, error?}`.
- `GET /api/lab/memory` returns `{words: [{word, valence, pi_vs_air, memory_scale, glomeruli}], warnings: [...]}`.
- `POST /api/lab/reset` archives the fly and returns the archive path.
- `GET /api/lab/odor?word=` returns `{word, glomeruli, error?}`.
- One lab job runs at a time and takes the same simulation lock as chat requests.

**Chat integration**
- `/api/talk` and `/api/stimulate` responses gain `memories: [{word, valence, pi_vs_air}]`, listing up to 3 learned words found in the message text.
- Matching uses whole-word match after normalisation, with no Claude involved.
- Each entry comes from a cached single-word test against air. The cache is invalidated when memory changes.
- The card shows one line per entry.

## 10. Error handling

| Failure | Behavior |
|---|---|
| Vault missing | Created on first write with `Fly.md` |
| Malformed note / bad or mismatched `.npz` | Word skipped; warning in the memory panel |
| Invalid word (empty, >30 chars, punctuation only) | 422 from the API; client-side check |
| CS+ equals CS− | 409, "pick two different words" |
| Natural mode, DAN mean < `dan_min_hz` | Trial flagged ⚠; result explains weak teaching |
| Simulation error or timeout mid-protocol | Job `failed`, memory unchanged, error shown |
| Server restart mid-job | Job lost; memory unchanged (written only on success) |
| Concurrent jobs or chat | Queued behind the shared lock; the page shows "waiting for the brain" |

## 11. Testing

**Unit tests** (default suite, no real connectome):
1. **odor:** determinism, exclusions never chosen, Thai words, normalisation, invalid words.
2. **plasticity:** depression only where KC and DAN coincide; floor; extinction moves toward 1 but never past it; non-KC→MBON synapses untouched.
3. **memory:** product order-independence; removing a word restores exactly; `scale = 0` is identity.
4. **tmaze:** equal drives give PI ≈ 0; sign follows the table; same seed gives the same result.
5. **vault:**
   - round-trip;
   - delete archives;
   - `memory_scale` edit applies;
   - app fields restored;
   - malformed note warns;
   - mismatched `.npz` refused;
   - writes are atomic (no partial file on simulated failure).
6. **protocol:** trial order per preset with a stub `simulate_fn`; failure leaves memory unchanged; fresh-fly mode ignores the vault.
7. **lab API:** job lifecycle, 422/409, reset, odor endpoint, `memories` in chat responses.

**Validation gate** (`@pytest.mark.slow`, real connectome; must pass before Lab UI work): success criteria 1–5 and 8 from §1, plus natural mode reporting DAN rates (informational, never fails). Assertions are not loosened to pass. If a direction fails, work stops and the result is reported.

**Manual check:**
1. Run the appetitive preset in the browser.
2. Open the vault in Obsidian and confirm the graph links.
3. Set `memory_scale: 0` and confirm the chat line disappears.
4. Delete the word note and confirm the memory is archived.

## 12. Out of scope (v1)

- Memory decay over time.
- Second-order conditioning.
- Distinct memory phases (STM, ARM, LTM).
- Learning during normal chat; chat only reads memory.
- Multiple flies.
- Positive (potentiating) plasticity rules.
- Odor concentration.

## 13. References

- Shiu, P. K. et al. "A Drosophila computational brain model reveals sensorimotor processing." *Nature* (2024). The base model; it has no plasticity.
- Aso, Y. et al. "The neuronal architecture of the mushroom body provides a logic for associative learning." *eLife* (2014). Compartments and MBON valence.
- Hige, T. et al. "Heterosynaptic plasticity underlies aversive olfactory learning in Drosophila." *Neuron* (2015). Dopamine-induced KC→MBON depression.
- Tully, T. & Quinn, W. G. "Classical conditioning and retention in normal and mutant Drosophila melanogaster." *J Comp Physiol A* (1985). The T-maze preference index.
- Dorkenwald, S. et al. "Neuronal wiring diagram of an adult brain." *Nature* (2024). The FlyWire connectome.

## 14. Amendment (2026-10-30): the Lab fly is the connectome's memory centre

### Why
The validation gate (§11) stopped on the whole-brain model, and three read-only probes found the cause.
- **Whole brain:** any odor, even when driven straight into projection neurons, spreads to about 96% of antennal-lobe glomeruli at about 170 Hz. As a result, every word activates the same 44–50% of Kenyon cells (Jaccard 0.89–0.97), and training one word changes unrelated words almost equally.
- **KC→KC recurrence ruled out:** removing it did not help.
- **Memory-centre sub-circuit:** extracting the mushroom-body circuit with its connectome wiring unchanged gives a sparse, word-specific code (6–9% of KCs, Jaccard 0.006–0.03) and trials of about 0.7 s.
- **Remaining gap:** MBONs were silent, so learning had nothing to depress.

The user chose this direction in chat on 2026-10-30. The probe numbers are recorded in the implementation report.

### Changes (these override §1–§11 where they conflict)
1. **Circuit.** Lab and learning simulations run on a **sub-circuit**, not the whole brain:
   - **Neurons kept:** all projection neurons that synapse onto KCs (uniglomerular and others), all KCs, all MBONs, APL, DPM, PAM and PPL1.
   - **Synapses:** every synapse among these neurons is kept exactly as in v783 (signs and counts); all others are dropped.
   - **Engine:** the same `brain.simulate` runs on it unchanged.
   - **Chat:** chat simulations still use the whole brain.
   - **Labelling:** the UI and every experiment note say "memory centre (mushroom body) of the connectome, with the antennal lobe bypassed".
2. **Word → odor.** A word drives the **uniglomerular projection neurons** of its 3 glomeruli, not the ORNs. The pool, the exclusions and `odor_code` are unchanged. `odor_rate_hz` is calibrated so a word activates 5–10% of KCs; the probe found about 400 Hz.
3. **MBON spontaneous activity.** Every Lab simulation gives all MBONs a background Poisson input at `mbon_background_hz`. This stands in for their inputs from outside the memory centre, and it is calibrated so naive MBONs fire at a realistic spontaneous rate. The target range and its source are recorded in `memory.yaml`; if no source is found, it is labelled an assumption. It is one documented parameter, never tuned per test.
4. **T-maze size.** `test_trials` is 100 flies (real T-maze groups are about 100). The page shows the sampled PI ± SE.
5. **Gate uses expected PI.** Validation checks use the **expected PI**: the mean over flies of `2·sigmoid(β·Δdrive) − 1`, which is deterministic. Thresholds are unchanged: naive |PI| < 0.15, appetitive > +0.2, aversive < −0.2, extinction lowers |PI|, specificity < 0.1, KC 5–10%. One training trial must take < 5 s.
6. **Natural mode.** Sugar barely drives PAM in this connectome (6.6 Hz vs 6.4 Hz for odor alone). This is reported honestly through the existing weak-dopamine flag, with no change.

### Still binding
- The learning rule (§5), per-word memory, the vault (§8), the Lab page and API (§9) and the error handling (§10) are unchanged.
- The rule that gate assertions are never loosened stands. If learning fails the published directions in this circuit, work stops and the findings are recorded.

## 15. Pre-registered readout (2026-10-30, committed before any run with it)

### Why
With the §14 circuit, the per-type valence table from §6/R4 gave flat or wrong-signed learning. Before running again, the readout was re-derived from the literature alone, without looking at simulation results. The research, with quotes and sources, is in the SDD workspace (`readout-research.md`). The user approved this approach in chat with a strict budget: run the gate once with this rule; if it fails, stop and ask.

### Rule (overrides §6 and ruling R4)
1. **MBON sign from connectome dopamine identity.** For each MBON, let P = its PAM synapses and Q = its PPL1 synapses (direct DAN→MBON, from v783).
   - P > Q gives sign −1 (avoid).
   - Q > P gives sign +1 (approach).
   - P + Q < 5, or P = Q, gives sign 0 (excluded).

   This follows the "opposite valence" organisation: reward dopamine depresses avoidance-promoting outputs, and punishment dopamine depresses approach-promoting outputs (Aso et al. 2014b eLife; Aso & Rubin 2016 eLife; Bennett et al. 2021 Nat Commun). The sign table is computed once and frozen; the Aso 2014b per-type table is no longer used for the drive.
2. **Drive.** `V(odor) = Σ_m s_m · r_m`: the plain sum over MBONs of sign × mean test-window rate, per fly, not normalised.
3. **Choice and PI.** Unchanged in form: `P(A) = sigmoid(β · (V_A − V_B))` per fly, and the gate uses the expected PI. β is calibrated **only on naive (untrained) flies**, so naive expected |PI| < 0.15 across the 5 pre-set pairs, before any training run.
4. **Fixed learning parameters.** η = 0.5 and ε = 0.2 are fixed in advance and not calibrated on learning results. odor_rate_hz 300, mbon_background_hz 12 and test_trials 100 stay as §14 calibrated them.
5. **Independent seeds per T-maze arm** for sampled PIs. This removes the shared-seed bias; it does not affect the expected-PI gate.

### Known limitations (accepted in advance, not corrected after seeing results)
- The rule holds "in general". γ3/γ3β′1 and α1 are documented exceptions and will carry the rule's sign anyway.
- No published model takes readout signs directly from connectome DAN identity, so this is an inference consistent with the literature.

### Gate
The §14 gate is unchanged in its thresholds and runs once. **If any learning direction fails, the feature stops, and the user is asked whether to switch to a classic rate-based mushroom-body model (option 2).** There is no further tuning.

## 16. Option 2 (2026-10-30): connectome-wired rate model of the memory centre

### Why
The §15 pre-registered spiking run failed. Learning moved the summed MBON drive by about 20 Hz, while innate differences between untrained words were about 245 Hz, because the KC→MBON strengths came from raw synapse counts. The user chose option 2 with choice A in chat on 2026-10-30. The stop-and-ask rule still applies.

### Model (replaces the spiking simulation for Lab runs only; chat is unchanged)
- **Circuit:** the §14 memory-centre sub-circuit (PNs, KCs, APL, MBONs, PAM, PPL1).
- **PN→KC:** connectome synapse counts, normalised so each KC's input weights sum to 1.
- **KC→MBON (choice A):** every KC→MBON connection present in v783 (count > 0) starts at one equal strength `w0`; absent connections stay absent.
- **Steady-state rates, per fly, per odor presentation (dimensionless rates scaled to Hz):**
  1. **PNs:** each PN of the word's 3 glomeruli gets `r_PN = 1 + ξ`; all other PNs are 0. ξ is per-fly Gaussian noise with SD `noise_sd`.
  2. **KCs:** `r_KC = max(0, h_KC − θ − g_APL · mean(r_KC))`, with `h_KC = W_PN→KC · r_PN`. This is solved by fixed-point iteration until it converges, with a capped number of iterations; the cap is an error if hit.
  3. **MBONs:** `r_MBON = max(0, b + Σ_KC w_eff · r_KC)`. `w_eff` is `w0` times the per-word memory factors (§5, unchanged).
  4. **DANs** are set by the teaching signal: the taught group (PAM or PPL1) at `dan_rate_hz`, every other DAN at 0. Odor-alone and test trials have all DANs at 0. Natural mode is not available in this model; the UI hides it here.
- **Interface:** the model exposes the same interface as `brain.simulate` (inputs → FiringRates with `mean_hz` and per-fly `trial_hz`). Protocol, plasticity, memory, T-maze and readout code are reused unchanged.
- **Readout:** §15 rule (dopamine-identity signs, plain signed sum, expected-PI gate).

### Pre-registration (calibrated on untrained flies only, committed before any training run)
1. `θ`, `g_APL`: a word activates 5–10% of KCs (active means `r_KC > 0`) for the 5 gate words.
2. `b`: the untrained MBON mean equals the measured resting rate of about 12 Hz (Hafez et al. 2023).
3. `w0`: chosen so that an untrained odor raises the mean MBON rate by about 50% over baseline. This is a stated modelling assumption, set before training.
4. `noise_sd`: 0.1.
5. `β`: naive expected |PI| < 0.15 for the 5 pre-set naive pairs, using the largest β that satisfies this.
6. **Fixed in advance:** η 0.5, ε 0.2, floor 0.05, test_trials 100.

### Label (UI and experiment notes)
"Connectome-wired rate model of the fly's memory centre — wiring from FlyWire v783; starting KC→MBON strengths assumed equal; firing-rate dynamics, not spikes."

### Gate
The §14 thresholds are unchanged. It runs once, after the calibration commit. If any check fails: stop, record the result in the findings document, and ask the user, recommending the next path.

### Unchanged
§8 vault, §9 Lab page and API (natural-mode option hidden), §10 error handling. Tasks 6–8 follow once the gate passes.
