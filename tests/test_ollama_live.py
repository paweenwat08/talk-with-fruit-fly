"""Live check against a real local Ollama (skipped unless it answers with the model).

Run: .venv/Scripts/python -m pytest -m live tests/test_ollama_live.py -s
"""
import time
from pathlib import Path

import httpx
import pytest
import yaml

from flybrain.channels import load_config
from flybrain.feelings import load_feelings
from flybrain.translators import ollama

pytestmark = pytest.mark.live
REAL_CONFIG = Path(__file__).resolve().parents[1] / "config" / "channels.yaml"
HOST, MODEL = "http://127.0.0.1:11434", "qwen3:8b"


def _ollama_ready() -> bool:
    try:
        names = [m["name"] for m in httpx.get(f"{HOST}/api/tags", timeout=2).json()["models"]]
    except Exception:
        return False
    return MODEL in names


@pytest.fixture(scope="module")
def config():
    if not _ollama_ready():
        pytest.skip(f"Ollama with {MODEL} not answering at {HOST}")
    raw = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    ids = [int(i) for e in raw["channels"].values() for i in e["root_ids"]]
    cfg = load_config(REAL_CONFIG, {i: n for n, i in enumerate(ids)})
    cfg.feelings = load_feelings(REAL_CONFIG.parent / "feelings.yaml", cfg.channels)
    return cfg


@pytest.mark.parametrize("text,expected", [
    ("Here's a drop of sugar water", {"sugar", "water"}),
    ("This tastes bitter and nasty", {"bitter"}),
    ("I'm blowing on your antennae", {"antenna_touch"}),
    ("A big shadow is coming at you!", {"looming"}),
    ("นี่น้ำตาล", {"sugar"}),
    ("ดื่มน้ำเปล่าหน่อย", {"water"}),
    ("เป่าลมใส่หนวด", {"antenna_touch"}),
    ("How do you feel today?", set()),
])
def test_live_ollama(config, text, expected):
    start = time.perf_counter()
    plan = ollama.translate(text, config, env={"OLLAMA_HOST": HOST, "OLLAMA_MODEL": MODEL})
    took = time.perf_counter() - start
    print(f"\n[{took:5.1f}s] {ascii(text)} -> {plan.channels} unmapped={plan.unmapped!r}")
    assert {c for c, _ in plan.channels} - {"hearing"} == expected  # any message may also be "heard"
