"""Scientific validation gate (spec §11 as amended by §14), on the memory centre
(mushroom body) of the connectome with the antennal lobe bypassed.

Thresholds are the spec's and are never loosened. Checks use the deterministic
expected PI (§14.5); the sampled 100-fly PI +- SE is printed beside it.
Run: .venv/Scripts/python -m pytest -m slow tests/test_learning_gate.py -s
"""
import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest

from flybrain.brain import simulate
from flybrain.channels import load_config
from flybrain.mb_circuit import build_mb_circuit
from flybrain.memory_config import load_memory_config
from flybrain.models import SimSettings
from flybrain.odor import odor_code, odor_inputs
from flybrain.protocol import ProtocolRequest, _merge, background, run_protocol
from flybrain.protocol import test_preference as tpref

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "processed" / "brain_weights.npz"
INDEX = ROOT / "data" / "processed" / "neuron_index.parquet"
MEMORY = ROOT / "config" / "memory.yaml"
CHANNELS = ROOT / "config" / "channels.yaml"

SEED = 0  # every simulation below uses this seed scheme (protocol: seed + trial index)
KC_WORDS = ["treat", "apple", "danger", "water", "music"]
NAIVE_PAIRS = [("apple", "pear"), ("cat", "dog"), ("sun", "moon"), ("red", "blue"), ("bread", "salt")]
CS_PLUS, CS_MINUS = "treat", "apple"
UNRELATED = "apple"  # specificity word; shares no glomerulus with CS_PLUS (asserted)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (WEIGHTS.exists() and INDEX.exists()), reason="real weights not built"),
]


@pytest.fixture(scope="module")
def lab():
    from flybrain.weights import load_weights

    full = load_weights(WEIGHTS, INDEX)
    w = build_mb_circuit(full, MEMORY)
    mcfg = load_memory_config(MEMORY, w, receptor_types=full.cell_types)
    return {"w": w, "mcfg": mcfg, "full": full, "settings": SimSettings(seed=SEED, deadline_s=3600.0), "cache": {}}


def _show(tag, res):
    print(f"\n{tag}: expected PI {res['expected_pi']:+.3f} | sampled {res['n_a'] + res['n_b']}-fly "
          f"PI {res['pi']:+.2f} +- {res['se']:.2f}", flush=True)


def _train(lab, preset):
    if preset not in lab["cache"]:
        req = ProtocolRequest(preset, CS_PLUS, CS_MINUS)
        lab["cache"][preset] = run_protocol(req, lab["w"], lab["mcfg"], {}, simulate, lab["settings"])
    return lab["cache"][preset]


def test_kc_sparse(lab):
    w, m = lab["w"], lab["mcfg"]
    one = dataclasses.replace(lab["settings"], trials=1, sim_ms=float(m.params["trial_ms"]))
    fracs = {}
    for word in KC_WORDS:
        out = simulate(w, _merge(background(m), odor_inputs(word, m)), one)
        fracs[word] = float(np.mean(out.mean_hz[m.kc_rows] >= m.params["kc_threshold_hz"]))
    print(f"\nKC active fractions: {fracs}", flush=True)
    assert all(0.05 <= f <= 0.10 for f in fracs.values()), fracs


def test_naive_indifferent(lab):
    pis = {}
    for a, b in NAIVE_PAIRS:
        res = tpref(a, b, lab["w"], lab["mcfg"], {}, simulate, lab["settings"])
        _show(f"naive {a}/{b}", res)
        pis[(a, b)] = res["expected_pi"]
    assert all(abs(p) < 0.15 for p in pis.values()), pis


def test_appetitive(lab):
    res = _train(lab, "appetitive")["result"]
    _show(f"appetitive {CS_PLUS} vs {CS_MINUS}", res)
    print(f"  vs air: expected {res['expected_pi_vs_air']:+.3f}, sampled {res['pi_vs_air']:+.2f}", flush=True)
    assert res["expected_pi"] > 0.2


def test_aversive(lab):
    res = _train(lab, "aversive")["result"]
    _show(f"aversive {CS_PLUS} vs {CS_MINUS}", res)
    print(f"  vs air: expected {res['expected_pi_vs_air']:+.3f}, sampled {res['pi_vs_air']:+.2f}", flush=True)
    assert res["expected_pi"] < -0.2


def test_extinction_reduces(lab):
    av = _train(lab, "aversive")["result"]
    ex = _train(lab, "extinction")["result"]
    _show("after aversive", av)
    _show("after extinction", ex)
    assert abs(ex["expected_pi"]) < abs(av["expected_pi"])


def test_specificity(lab):
    w, m, s = lab["w"], lab["mcfg"], lab["settings"]
    assert not set(odor_code(UNRELATED, m.glomeruli)) & set(odor_code(CS_PLUS, m.glomeruli))
    trained = _train(lab, "appetitive")["updated"]
    before = tpref(UNRELATED, None, w, m, {}, simulate, s)
    after = tpref(UNRELATED, None, w, m, {CS_PLUS: trained}, simulate, s)
    _show(f"{UNRELATED} vs air, naive", before)
    _show(f"{UNRELATED} vs air, after appetitive '{CS_PLUS}'", after)
    delta = after["expected_pi"] - before["expected_pi"]
    print(f"  specificity delta {delta:+.3f}", flush=True)
    assert abs(delta) < 0.1


def test_natural_mode_reports(lab):
    """Informational (spec §14.6): DAN rates in natural mode; never asserts."""
    w, m, s = lab["w"], lab["mcfg"], lab["settings"]
    channels = load_config(CHANNELS, w.index_of)
    for signal in ("reward", "punishment"):
        cid = m.natural[signal]
        if cid in channels.disabled:
            print(f"\nnatural {signal}: channel '{cid}' is disabled in the MB circuit "
                  f"({channels.disabled[cid]})", flush=True)
            continue
        preset = "appetitive" if signal == "reward" else "aversive"
        out = run_protocol(ProtocolRequest(preset, CS_PLUS, None, mode="natural", pairings=1), w, m, {},
                           simulate, s, channels_cfg=channels)
        print(f"\nnatural {signal}: DAN {out['trials'][0]['dan_hz']:.1f} Hz flags {out['result']['flags']}", flush=True)
    one = dataclasses.replace(s, trials=1, sim_ms=float(m.params["trial_ms"]))
    r = simulate(w, _merge(background(m), odor_inputs(CS_PLUS, m)), one).mean_hz
    print(f"odor alone in the MB circuit: PAM {r[m.pam_rows].mean():.1f} Hz, PPL1 {r[m.ppl1_rows].mean():.1f} Hz "
          f"(dan_min_hz {m.params['dan_min_hz']})", flush=True)


def test_trial_speed(lab):
    w, m, s = lab["w"], lab["mcfg"], lab["settings"]
    one = dataclasses.replace(s, trials=1, sim_ms=float(m.params["trial_ms"]))
    inputs = _merge(background(m), odor_inputs(CS_PLUS, m), {int(r): m.params["dan_rate_hz"] for r in m.pam_rows})
    t = time.perf_counter()
    simulate(w, inputs, one)
    dt = time.perf_counter() - t
    print(f"\none training trial: {dt:.2f} s", flush=True)
    assert dt < 5.0
