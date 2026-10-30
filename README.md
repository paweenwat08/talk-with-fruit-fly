# talk-with-fruit-fly

## Set up (fresh clone)

1. Create a virtual environment: `python -m venv .venv`
2. Install dependencies: `.venv/Scripts/python -m pip install -r requirements.txt`
3. Get the FlyWire data (v783, CC BY-NC 4.0; see `docs/dataset.md`). Set `CODEX_API_TOKEN` to your FlyWire Codex API token in your environment, then run `scripts/download_codex.py` once per product:
   `.venv/Scripts/python scripts/download_codex.py connections`
   `.venv/Scripts/python scripts/download_codex.py cell_types`
   The files land in `data/raw/` (git-ignored).
4. Build the weights (writes `data/processed/`):
   `.venv/Scripts/python scripts/build_brain_weights.py`

## Run it

1. Optional: set `ANTHROPIC_API_KEY` (and optionally `FLYBRAIN_MODEL`). The stimulus chips work without it; only typed messages need it.
2. Start the server:

```bash
.venv/Scripts/python -m uvicorn flybrain.api:create_app --factory --port 8000
```

3. Open http://localhost:8000

### Lab

The Lab is at http://localhost:8000/lab.html. Teach the fly a word, then see how 100 simulated flies choose in a T-maze.

- "This fly's memory" runs and "Reset fly" write to `<repo>/fruitflyVault`, your Obsidian vault, by default. "Fresh fly" never writes.
- `FLYBRAIN_VAULT` overrides the location (use an absolute path).
- Reset moves everything to `Archive/`; nothing is deleted.
- Deleting a word note forgets that word, and `memory_scale` in a note can be edited.
- The Lab uses a connectome-wired rate model of the memory centre (spec §16); chat uses the whole-brain spiking model.

Model of anatomical connectivity, not a recording of a living fly. Connectome data: FlyWire (Dorkenwald et al. 2024; Schlegel et al. 2024), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
