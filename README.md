# talk-with-fruit-fly
## Run it

1. Build the brain weights (needs the raw FlyWire data in `data/raw/`):
   `.venv/Scripts/python scripts/build_brain_weights.py`
2. Set your API key: `ANTHROPIC_API_KEY` (optionally `FLYBRAIN_MODEL`).
3. Start the server:

```bash
.venv/Scripts/python -m uvicorn flybrain.api:create_app --factory --port 8000
```

4. Open http://localhost:8000

Model of anatomical connectivity, not a recording of a living fly. Connectome data: FlyWire (Dorkenwald et al. 2024; Schlegel et al. 2024), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
