# talk-with-fruit-fly 🪰

**Chat with a simulated fruit fly brain built from the real wiring map of a fly.**

You type a message, in English or Thai. An AI turns it into what a fly can sense: sugar, water,
bitter, a touch on the antenna, or a shadow coming closer. Those senses go into a computer model
wired like the brain of a real fruit fly (about 140,000 neurons, from the
[FlyWire](https://flywire.ai) connectome). The fly answers with what its brain does: it reaches
out to eat, cleans its antenna, jumps away, or leans back.

| Chat (English or Thai) | See the brain |
|---|---|
| ![Chatting with the fly: sugar water makes it reach out to eat, a Thai message about a shadow makes it take off](docs/images/chat.jpg) | ![Replay of the 1,809 neurons that fired above rest, at their real positions in the fly brain](docs/images/brain-map.jpg) |

> **ภาษาไทย:** คุยกับแมลงวันผลไม้จำลอง ที่ต่อสมองตามแผนผังเส้นประสาทจริงของแมลงวัน (ประมาณ
> 140,000 เซลล์ จาก FlyWire) พิมพ์ไทยหรืออังกฤษได้ AI จะแปลข้อความเป็นสิ่งที่แมลงวันรับรู้ได้
> เช่น รสหวาน น้ำ รสขม การสัมผัสหนวด หรือเงาที่พุ่งเข้าหา แล้วดูว่าสมองแมลงวันตอบสนองยังไง
> มีหน้า Lab ให้ลองสอนคำใหม่ แล้วดูว่าแมลงวันจำลอง 100 ตัวเลือกทางไหนในทางแยกรูปตัว T

### What you can do

- **Chat** and see the fly's reaction, with bars that show how strongly each sense arrived.
- **See the brain:** a replay of the neurons that fired, drawn where they really sit in the fly's brain.
- **Teach it words in the Lab:** pair a word with something good or bad, then watch 100 simulated
  flies choose in a T-maze.
- **Train it to answer:** up to 10 cue → answer pairs, for example หิว → กิน.

### Honest notes

- This is a **model of how the brain is wired**, not a recording of a living fly. It can't think or
  understand words. It only reacts to the five senses above.
- The chat uses a spiking model of the whole brain. The Lab's learning uses a simpler model of the
  fly's memory centre (the mushroom body), wired from the same map. The whole-brain model didn't
  pass the learning test, and `docs/superpowers/findings/` explains why.
- "Getting used to it" (a sense repeated quickly arrives weaker) is a rule in the app, inspired by
  real flies. It isn't part of the brain model.
- **Made with AI.** I designed and directed this project, tested it and made the decisions. Most
  of the code was written with [Claude Code](https://claude.com/claude-code).

### What you need

- A computer that runs Python 3.14 (Windows is tested), and a few GB of free space (the brain data alone is about 250 MB).
- A free FlyWire Codex account, for downloading the connectome.
- Optional: [Ollama](https://ollama.com), for free AI translation on your own computer (its
  `qwen3:8b` model is about 5 GB). Without it, typed messages are matched by keywords.

### Credits and licence

- Brain data: FlyWire, FAFB v783 (Dorkenwald et al. 2024, *Nature*; Schlegel et al. 2024),
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). **Non-commercial use only.**
  See [DATA_LICENSE.md](DATA_LICENSE.md) and [docs/dataset.md](docs/dataset.md).
- Code: [MIT](LICENSE). The data licence still applies to anything built from the data.

---

## Set up (fresh clone)

1. Create a virtual environment and install the packages:
   `python -m venv .venv`
   `.venv/Scripts/python -m pip install -r requirements.txt`
2. Get a free FlyWire Codex API token (sign in at https://codex.flywire.ai) and set it as `CODEX_API_TOKEN` in your environment. The data is FlyWire v783, CC BY-NC 4.0 (see `docs/dataset.md`).
3. Run the setup script. It skips what's done, downloads the connectome, builds the brain weights, fetches the neuron positions for the brain map, and says exactly what to do if a step needs you:
   `.venv/Scripts/python scripts/setup_fly.py`
   (`--check` only reports.) The starter fly in `starter/` is loaded into your empty vault the first time the server starts.

The manual steps the script runs: `scripts/download_codex.py connections`, `scripts/download_codex.py cell_types`, `scripts/build_brain_weights.py`, `scripts/build_brain_map.py`.

## Run it

1. Optional: pick a translator for typed messages (see [Translators](#translators)). With nothing set, typed messages still work through keyword matching, and the stimulus chips never need a translator.
2. Start the server:

```bash
.venv/Scripts/python -m uvicorn flybrain.api:create_app --factory --port 8000
```

3. Open http://localhost:8000

### What the fly can do

Four behaviors are read from the brain model's descending and motor neurons (`config/channels.yaml`):
feeding (MN9), antennal grooming (aDN1), escape takeoff (Giant Fiber) and backing away (MDN, the
"moonwalker" neurons). Backing away is weak in this model: only a strong looming shadow drives MDN
(about 3 Hz from 0 at rest; every other sense stays under 0.3 Hz), so its threshold is 2 Hz and the
chat words it as "starts to lean back".

**Getting used to it.** The brain model has no memory between messages. The app adds sensory
adaptation at the input: a sense sent 2+ times within 2 minutes arrives one level weaker, 4+ times
two levels weaker, and it recovers after a pause. The chat says when this happens. This is an app
rule inspired by receptor adaptation in real flies, not a fitted model.

### Brain map

Hold (or right-click) a reply and pick "See the brain": a replay of the neurons the simulation drove above rest, in 50 ms steps, at their real positions (front view). It needs the public FlyWire annotation table once (~32 MB, Schlegel et al. 2024): save
https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
as `data/raw/flywire_annotations/Supplemental_file1_neuron_annotations.tsv` (git-ignored). The server builds `data/processed/brain_map.bin` from it on first use (or run `.venv/Scripts/python scripts/build_brain_map.py`). Without it, the button is hidden. See `docs/dataset.md` for the source and licence note.

### Translators

A translator turns a typed message (English or Thai) into the fly's 5 senses: sugar, water, bitter, antenna touch and looming shadow. There are four backends:

| Backend | What it needs | Card label |
|---|---|---|
| `claude` | `ANTHROPIC_API_KEY` (model: `FLYBRAIN_MODEL`, default `claude-opus-5-5`) | Claude |
| `ollama` | [Ollama](https://ollama.com) running locally, free. `OLLAMA_HOST` (default `http://127.0.0.1:11434`), `OLLAMA_MODEL` (default `qwen3:8b`; run `ollama pull qwen3:8b` first) | qwen3:8b (local, Ollama) |
| `local` | A model loaded in another app on this computer (LM Studio, Jan, llama.cpp server), no key: `FLYBRAIN_LOCAL_BASE_URL` (optional, must be 127.0.0.1/localhost; unset, LM Studio `:1234` and Jan `:1337` are tried), `FLYBRAIN_LOCAL_MODEL` (optional; unset, the first loaded model) | <model> (local app) |
| `openai` | Any OpenAI-compatible API (OpenAI, Groq, OpenRouter, vLLM...): `FLYBRAIN_OPENAI_BASE_URL` (e.g. `https://api.openai.com/v1`), `FLYBRAIN_OPENAI_API_KEY`, `FLYBRAIN_OPENAI_MODEL` | <model> (OpenAI-compatible API) |
| `keyword` | Nothing. Uses the English and Thai word lists under `keywords:` (and the Thai `keyword_guards:`) in `config/channels.yaml` | keywords |

`FLYBRAIN_TRANSLATOR` picks one. The default, `auto`, checks once at startup and uses Claude if `ANTHROPIC_API_KEY` is set. Otherwise it uses Ollama if it answers within 2 s and has the model, then a local AI app with a model loaded, then `openai` if its three settings are set, and keywords last. Set `claude`, `ollama`, `local`, `openai` or `keyword` to force one.

If the chosen backend fails for a message (no key, server down, HTTP error), that message falls back to keywords. The card then says "translated by keywords (fallback: <reason>)".

#### Settings panel

The gear button on both pages opens Settings: pick the translator, choose an Ollama model, pick a local AI app (LM Studio, Jan, llama.cpp), set an OpenAI-compatible API or a Claude key, and run "Test translator". Saving switches the translator at once, without a restart.

- Settings are saved to `.env.flybrain.json` in the repo root (git-ignored). `FLYBRAIN_SETTINGS` sets a different path.
- Values in that file override the environment variables above; environment variables fill in whatever the file doesn't set.
- API keys are stored only in that file. The page never receives them back; it only shows "Key saved ✓".
- The settings endpoints (`/api/settings...`) are meant for local use. uvicorn binds to 127.0.0.1 by default; don't expose the server on a network without adding authentication.

**Feelings.** Translators don't pick senses directly. They name feelings from a fixed list (`config/feelings.yaml`: Sweet craving, Thirst, Disgust, Fear, Touch, Good, Bad, Hunger), each with a percent, and a fixed table turns each feeling into the sense it sends: under 15% isn't sent, 15-39% is low, 40-69% medium, 70% and up high. Good, Bad and Hunger have no sense yet, so the card shows them as "the fly can't feel this yet". The keyword translator and the sense chips report feelings too, at fixed strengths.

Every backend's output is checked against the fixed feeling list. Unknown feelings are dropped, invalid replies are retried once and then treated as "no sensory channel", and senses only come from the feeling table. So a weak model can't invent a sense. With Ollama, `qwen3:8b` takes a few seconds per message on a typical PC; the first message also loads the model.

### Lab

The Lab is at http://localhost:8000/lab.html. Teach the fly a word, then see how 100 simulated flies choose in a T-maze.

- "This fly's memory" runs and "Reset fly" write to `<repo>/fruitflyVault`, your Obsidian vault, by default. "Fresh fly" never writes.
- `FLYBRAIN_VAULT` overrides the location (use an absolute path).
- Reset moves everything to `Archive/`; nothing is deleted.
- **Starter fly:** an empty vault is filled on startup with `starter/` (committed): it already knows honey/smoke and น้ำผึ้ง/ควัน and answers หิว→กิน, ง่วง→นอน, กลัว→บิน, hungry→eat, sleepy→sleep, scared→fly. Existing memory is never overwritten. "Start from the starter fly" in the Lab archives the current memory and loads it again. Rebuild it with `.venv/Scripts/python scripts/build_starter_fly.py --force`.
- Deleting a word note forgets that word, and `memory_scale` in a note can be edited.
- The Lab uses a connectome-wired rate model of the memory centre (spec §16); chat uses the whole-brain spiking model.

**Train it to answer** (bottom of the Lab page). List up to 10 questions, each a cue word with a right answer and 1–3 wrong ones, then press Train. In chat, a message that contains a trained cue (for example "หิวข้าวมั้ย" for the cue หิว) shows the answer 100 simulated flies' brains pick.
- The fly memorises pairs; it doesn't understand them. Untrained cues get no answer, and beyond about 10 questions memories interfere.
- Saved in the vault under `Answers/` (`Answers.md` is readable in Obsidian); Reset archives it with everything else.
- Real-model check: `.venv/Scripts/python -m pytest -m slow tests/test_answer_gate.py`.

Model of anatomical connectivity, not a recording of a living fly. Connectome data: FlyWire (Dorkenwald et al. 2024; Schlegel et al. 2024), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
