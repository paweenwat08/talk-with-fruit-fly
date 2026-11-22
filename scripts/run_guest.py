"""Start the app in guest mode for sharing through a tunnel (e.g. Cloudflare's cloudflared).

Guests can chat and run fresh-fly Lab experiments. They can't see or change settings, and can't
teach, reset, export or replace this fly's memory; simulations are capped per minute.
Listens on 127.0.0.1 only: the tunnel connects from this PC, nothing else on the network can.

    .venv/Scripts/python scripts/run_guest.py
    cloudflared tunnel --url http://localhost:8000
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ["FLYBRAIN_GUEST"] = "1"
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("flybrain.api:create_app", factory=True, host="127.0.0.1", port=8000)
