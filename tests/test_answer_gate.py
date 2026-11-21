"""Pre-registered check for "train the fly to answer" on the real rate model
(design docs/superpowers/specs/2026-11-21-train-to-answer-design.md).

Thresholds were fixed before this file was run: 3 Thai cue->answer pairs, 3 flies (seeds 1-3),
every pair right, and the right answer picked by at least 90 of 100 flies (a near-random vote
here once hid a correct brain preference behind T-maze walking noise).
Run: .venv/Scripts/python -m pytest -m slow tests/test_answer_gate.py -s
"""
from pathlib import Path

import pytest

from flybrain import answers as qa
from flybrain.mb_circuit import build_mb_circuit
from flybrain.memory_config import load_memory_config
from flybrain.models import SimSettings
from flybrain.rate_mb import load_rate_params, rate_base, rate_simulator

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "processed" / "brain_weights.npz"
INDEX = ROOT / "data" / "processed" / "neuron_index.parquet"
MEMORY = ROOT / "config" / "memory.yaml"
ITEMS = [{"cue": "หิว", "answer": "กิน", "wrong": ["นอน", "บิน"]},
         {"cue": "ง่วง", "answer": "นอน", "wrong": ["กิน", "บิน"]},
         {"cue": "กลัว", "answer": "บิน", "wrong": ["กิน", "นอน"]}]
MIN_VOTES = 90

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (WEIGHTS.exists() and INDEX.exists()), reason="real weights not built"),
]


@pytest.fixture(scope="module")
def model():
    from flybrain.weights import load_weights

    full = load_weights(WEIGHTS, INDEX)
    mb = build_mb_circuit(full, MEMORY)
    mcfg = load_memory_config(MEMORY, mb, receptor_types=full.cell_types)
    rp = load_rate_params(MEMORY)
    return rate_base(mb, mcfg, rp.w0), mcfg, rate_simulator(mcfg, rp)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_three_by_three_reaches_full_score(model, seed):
    base, mcfg, sim = model
    items = qa.parse_items(ITEMS)
    settings = SimSettings(seed=seed, deadline_s=3600.0)
    factors = qa.train_answers(items, base, mcfg, sim, settings)
    out = qa.self_test(items, base, mcfg, factors, sim, settings)
    for r in out["items"]:
        print(ascii(f"seed {seed} {r['cue']}: {r['counts']}"), flush=True)  # Windows consoles can't print Thai
        assert r["correct"], r
        assert r["counts"][r["answer"]] >= MIN_VOTES, r
    assert out["score"] == {"correct": 3, "total": 3}


def test_untrained_fly_does_not_already_know(model):
    """Before training, the brain must not already give all three right answers."""
    import numpy as np
    base, mcfg, sim = model
    items = qa.parse_items(ITEMS)
    out = qa.self_test(items, base, mcfg, np.ones(len(mcfg.syn_pos)), sim, SimSettings(seed=1, deadline_s=3600.0))
    assert out["score"]["correct"] < 3, out
