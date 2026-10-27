# Talk With a Fruit Fly — Design

- **Date:** 2026-10-27
- **Status:** Approved in brainstorming; awaiting spec review
- **Data:** FlyWire FAFB v783 (CC BY-NC 4.0), already in `data/raw/` and `data/processed/`

## 1. Goal

A website where a person types a message to a fruit fly and sees how a simulation of the real fly brain responds.

It is a **pure science demo**: the fly never produces made-up words. An AI translates the human message into stimuli the fly can actually sense; a whole-brain spiking simulation of the FlyWire connectome runs on those stimuli; the page shows which behaviors the resulting neural activity points to.

### Agreed decisions

| Topic | Decision |
|---|---|
| Realism | Pure science demo. Replies are neural activity and behavior, not sentences. |
| Text → stimulus | Claude translates free text into a fixed list of sensory channels and shows that translation. |
| Brain model | Whole-brain leaky integrate-and-fire (LIF) simulation, ported from Shiu et al., *Nature* 2024. |
| Reply UI | Layout C: chat thread; each reply card contains a fly illustration whose body parts light up. |
| Hosting | Local first; kept deployable for a public demo later (not built in v1). |

### Success criteria

1. "here's some sugar water" reliably lights up feeding (MN9 well above baseline).
2. Adding bitter to sugar visibly lowers feeding.
3. "something touches your antenna" lights up antennal grooming (aDN1).
4. "a shadow is coming!" stimulates the looming channel, and the page labels it as a shortcut. Unlike criteria 1–3, this result has no published baseline in the model paper. If the Giant Fiber does not respond, the page reports exactly that, and the spec does not count it as a failure.
5. "how do you feel?" gets an honest "no sensory channel for this" with no simulation run.
6. Every step (translation, stimulated neurons, rates, citations, run settings) is inspectable on the page.
7. A reply arrives in under ~10 s on a typical laptop CPU.

## 2. Architecture

```
Browser (static chat page, plain HTML/CSS/JS)
   │  POST /api/talk {message}        GET /api/channels
   ▼
FastAPI server (Python)
   ├─ translator : text → StimulusPlan            (Claude, schema-constrained)
   ├─ brain      : StimulusPlan → FiringRates     (PyTorch sparse LIF)
   └─ readout    : FiringRates → behaviors + top neurons (vs cached baseline)
   ▲
   │  loaded once at startup
data/processed/brain_weights.npz  +  data/processed/neuron_index.parquet
config/channels.yaml
```

### Units

| Unit | Path | Responsibility | Depends on |
|---|---|---|---|
| Channel config | `config/channels.yaml` | Single source of truth for input channels and behaviors: neuron root IDs, intensity rates, body region, citation, notes. | — |
| Weight builder | `scripts/build_brain_weights.py` | Offline: raw connections → signed sparse weight matrix + neuron index. | raw CSV |
| Config loader | `flybrain/channels.py` | Parse and validate `channels.yaml`; check every root ID exists in the neuron index; disable channels that fail. | index |
| Translator | `flybrain/translator.py` | `translate(text, channels) -> StimulusPlan`. Calls Claude with a fixed output schema. | Anthropic SDK |
| Brain | `flybrain/brain.py` | `simulate(plan, settings) -> FiringRates`. Pure function, no web or AI code. | torch, weights |
| Readout | `flybrain/readout.py` | `read(rates, baseline, channels) -> Reading` (behaviors, glow levels, top neurons). | index |
| Service | `flybrain/service.py` | Wires the units together; result cache; single-run lock and queue; baseline cache. | all above |
| API | `flybrain/api.py` | FastAPI routes, input validation, serves the static page. | service |
| Frontend | `web/index.html`, `web/app.js`, `web/style.css`, `web/fly.svg` | Chat UI and fly illustration. | API |

The Python package is called `flybrain/`, and its tests live in `tests/`. New dependencies are `fastapi`, `uvicorn`, `torch` (CPU build is fine), `anthropic`, `pyyaml` and `pytest`, added to `requirements.txt`.

### Data shapes

```python
StimulusPlan = {
    "channels": [{"id": "sugar", "intensity": "low" | "med" | "high"}],
    "unmapped": str | None,   # set when nothing in the message maps to a channel
}
FiringRates = {"mean_hz": float[N], "std_hz": float[N]}   # N ≈ 138,584 neurons
Reading = {
    "behaviors": [{"id", "label", "region", "state": "up"|"suppressed"|"none",
                   "glow": 0..1, "readout": [{"name", "rate_hz", "std_hz", "baseline_hz"}]}],
    "top_neurons": [{"root_id", "cell_type", "rate_hz", "delta_hz"}],   # 10 largest |delta|
}
```

### API

- `GET /api/channels` → enabled input channels (id, label, emoji, example prompt, note) for the UI hints.
- `POST /api/talk {message: str}` → `{translation: StimulusPlan, reading: Reading | null, sim_info: {trials, sim_ms, wall_s, cached}, citations: [...], notes: [...], error: str | null}`.
  `reading` is null when `unmapped` is set or when an error occurs.
- `POST /api/stimulate {channels: [...]}` → same response without translation. Used by the channel chips and as a fallback when the translator is unavailable.

## 3. Channels and behaviors (v1)

### Inputs

| id | Label | Stimulated neurons | Source |
|---|---|---|---|
| `sugar` | Sugar taste | Labellar sugar GRNs | Shiu et al. 2024 |
| `water` | Water taste | Water GRNs | Shiu et al. 2024 |
| `bitter` | Bitter taste | Bitter GRNs | Shiu et al. 2024 |
| `antenna_touch` | Antenna touch / wind | Johnston's organ mechanosensory neurons used for grooming | Shiu et al. 2024 |
| `looming` | Looming shadow | LPLC2 and LC4 visual projection neurons | Known Giant Fiber inputs (FlyWire cell types) |

### Behaviors

| id | Readout neurons | Body region | Expected trigger |
|---|---|---|---|
| `feeding` | MN9, plus the other proboscis motor neurons used in the paper | proboscis | sugar, water (up); bitter (suppressed) |
| `antennal_grooming` | aDN1 | antennae + front legs | antenna_touch |
| `escape` | Giant Fiber (DNp01) | wings + legs | looming |

### Rules

- **ID provenance:** root IDs come from the paper's published supplementary tables and released code, or from FlyWire Codex cell-type labels in `consolidated_cell_types.csv.gz`. Every entry stores its citation. If a channel's IDs can't be verified against v783, it is left out of v1 rather than guessed.
- **Startup check:** every listed ID must exist in the neuron index. A channel or behavior with missing IDs is disabled and a warning is logged.
- **Intensity:** `low`, `med` and `high` map to Poisson input rates of 50, 100 and 200 Hz, set per channel in YAML.
- **Shortcut label:** `looming` carries the note "shortcut: stimulates visual projection neurons directly, not the eye", and the UI shows it.
- **Suppression:** `feeding` is reported as `suppressed` when bitter is in the plan and the MN9 rate is lower than it would be for the same plan without bitter. In v1 that comparison run is executed only when the plan contains bitter plus at least one appetitive channel.
- **Adding channels later** only requires a YAML edit, no code change.

## 4. Simulation

### Model

A LIF network following Shiu et al. 2024. Parameters below are the starting values; the implementation must check them against the authors' released code and record any difference in a comment.

| Parameter | Value |
|---|---|
| Resting / reset potential | −52 mV |
| Spike threshold | −45 mV |
| Membrane time constant | 20 ms |
| Refractory period | 2.2 ms |
| Synaptic time constant | 5 ms |
| Synaptic delay | 1.8 ms |
| Weight per synapse | 0.275 mV × syn_count × sign |
| Time step | 0.1 ms |
| Simulated time per run | 1000 ms |
| Trials per run | 10 (paper: 30; configurable) |

### Weights

Built by `scripts/build_brain_weights.py`:
- connections are summed over neuropils per (pre, post) pair;
- sign comes from `nt_type`: ACH → +1; GABA, GLUT → −1; other types follow the paper's code, and the choice is documented in the script;
- output is a CSR matrix in `brain_weights.npz` (about 3.7M non-zeros, roughly 50–100 MB) plus `neuron_index.parquet` (row index, root_id, primary_type).

### Engine

Amended 2026-10-27: implemented with scipy.sparse (user-approved) instead of PyTorch; no GPU path.

- PyTorch sparse matrix–dense matrix product. The state is shaped `[N, trials]`, so all trials run in one batch. The GPU is used if present, otherwise the CPU.
- Each step, only the spike vector of that step propagates. Delay is implemented as a ring buffer of 18 steps.
- Stimulated neurons receive independent Poisson spike trains at the channel rate, injected as excitatory input.
- A fixed random seed makes identical plans give identical results.

### Service behavior

- The **baseline** (no stimulus) is computed once at startup and kept in memory.
- **Result cache:** an LRU cache keyed by the normalized plan (sorted channels and intensities), holding 64 entries.
- **Concurrency:** one simulation at a time behind a lock. Waiting requests get a queue position, and a run is aborted after 60 s.
- **Speed target:** under ~10 s wall time per uncached reply on a laptop CPU. If it's missed, lower trials or simulated time in config. The settings used are always returned in `sim_info`.

## 5. Translator

- Model: the latest Claude model available, via the `anthropic` SDK. The key comes from the `ANTHROPIC_API_KEY` environment variable.
- The prompt contains the enabled channel list (id, label, what it means physically) and the rules:
  - map only to listed channels;
  - pick an intensity;
  - if nothing a fly could physically sense is described, set `unmapped` to a short reason and suggest the closest channels.
- Output is forced through tool use / JSON schema with an `enum` of channel ids.
- Invalid output is retried once; after that the message is treated as unmapped.
- The translator never sees simulation results. Translation is one-way.

## 6. Reply panel (layout C)

- The page is a chat thread with a text box at the bottom (500-character limit). Each fly reply is a card.
- **Card contents, top to bottom:**
  1. An inline fly SVG with named regions: `proboscis`, `antennae`, `front-legs`, `wings`, `legs`.
  2. Translation chips, e.g. `🍬 sugar · high`, marked "AI translation".
  3. The behavior line, e.g. "Feeding · MN9 41 ± 6 Hz (baseline 0)".
  4. **Details ▸** (expandable): top 10 neurons (cell type, rate, Δ), `sim_info`, citations, notes such as the looming shortcut.
- **Region rendering:**

  | State | Look |
  |---|---|
  | `up` | green, with opacity scaled by `glow` |
  | `suppressed` (proboscis only) | red, retracted, small ✕ |
  | `none` | neutral grey |
  | grooming | adds a CSS "rubbing" animation |
  | escape | wings raised |
  | feeding | proboscis extended |

- **Glow:** `glow = min(1, delta_hz / glow_full_hz)`. A region is lit only if `delta_hz ≥ threshold_hz`; both values are set per behavior in YAML. Starting values are threshold 5 Hz and full glow at 50 Hz, to be tuned against the paper-check results.
- **Card states:**
  - **Thinking:** grey fly with "simulating 138,584 neurons…" and the queue position if waiting.
  - **Can't sense:** grey fly, the `unmapped` reason, and the enabled channels as clickable example prompts.
  - **Nothing happened:** grey fly with "no behavior crossed the threshold"; details are still available.
  - **Error:** short reason; the channel chips remain available.
- **Footer:** FlyWire attribution and a CC BY-NC 4.0 notice, plus "Model of anatomical connectivity, not a recording of a living fly."
- **Styling:** plain CSS, styled with the ui-ux-pro-max skill during implementation. Works at phone width.

## 7. Error handling

| Failure | Behavior |
|---|---|
| No API key, or Claude unreachable | `error: "translator unavailable"`; the UI points to the channel chips (`/api/stimulate`). |
| Claude output off-schema or unknown channel | Retry once, then treat as unmapped. |
| Channel IDs fail the startup check | Disable that channel, log a warning, hide it from `/api/channels`. |
| Weight file or index missing | Server refuses to start and prints the build command. |
| Simulation exception or > 60 s | `error: "simulation failed: <reason>"`; release the lock; the queue continues. |
| Empty or oversized message | Rejected client-side and server-side (HTTP 422). |

## 8. Testing

| # | Test | Kind |
|---|---|---|
| 1 | Weight builder on a tiny fixture CSV: signs, per-pair sums, index alignment. | unit |
| 2 | Weight builder on real data: total absolute synapses = 50,666,648; non-zeros = 3,732,460. | slow |
| 3 | Simulator on toy circuits: an excitatory 3-chain fires in order; an inhibitory link silences its target; no input gives zero spikes; same seed gives the same output. | unit |
| 4 | **Paper check** on the real connectome: sugar ⇒ MN9 ≫ baseline; sugar+bitter ⇒ MN9 lower than sugar alone; antenna_touch ⇒ aDN1 ≫ baseline. Must pass before UI work starts. | slow |
| 5 | Translator with a mocked client: schema enforcement, retry, unknown channel → unmapped. | unit |
| 6 | Translator live: about 10 example messages map to the expected channels. | live (needs API key) |
| 7 | Readout with fixed rates: behavior states, threshold, glow, top-neuron ranking. | unit |
| 8 | API: `/api/talk` and `/api/stimulate` end to end, with the simulator stubbed. | unit |
| 9 | Manual browser pass over every card state. | manual |

Slow and live tests are marked with pytest markers (`slow`, `live`) and are excluded from the default run.

## 9. Out of scope for v1

User accounts, saved chat history, streaming responses, multiple flies, the Docker image and the public deployment itself, any channels beyond the five listed, and photoreceptor-level vision.

v1 stays deployable by keeping configuration in environment variables, the single-run queue, and the licence notice. A public version still requires a separate review of the CC BY-NC terms and API-cost and rate limiting.

## 10. References

- Shiu, P. K. et al. "A Drosophila computational brain model reveals sensorimotor processing." *Nature* (2024).
- Dorkenwald, S. et al. "Neuronal wiring diagram of an adult brain." *Nature* (2024). https://www.nature.com/articles/s41586-024-07558-y
- FlyWire Codex: https://codex.flywire.ai/ ; guidelines: https://flywire.ai/guidelines
