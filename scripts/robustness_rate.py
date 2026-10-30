"""Informational robustness check of the rate-model gate (spec §16). Changes nothing.

Re-runs the gate's checks with committed parameters at other seeds and with fresh words
chosen before running. Run: .venv/Scripts/python scripts/robustness_rate.py
"""
import dataclasses
from pathlib import Path

import numpy as np

from flybrain.mb_circuit import build_mb_circuit
from flybrain.memory_config import load_memory_config
from flybrain.models import SimSettings
from flybrain.odor import odor_code, odor_inputs
from flybrain.protocol import ProtocolRequest, _merge, background, run_protocol
from flybrain.protocol import test_preference as tpref
from flybrain.rate_mb import load_rate_params, rate_base, rate_simulator
from flybrain.weights import load_weights

ROOT = Path(__file__).resolve().parents[1]
MEMORY = ROOT / "config" / "memory.yaml"
KC_WORDS = ["treat", "apple", "danger", "water", "music"]
GATE_PAIRS = [("apple", "pear"), ("cat", "dog"), ("sun", "moon"), ("red", "blue"), ("bread", "salt")]
FRESH_PAIRS = [("tree", "fish"), ("book", "rain"), ("fire", "bird"), ("milk", "stone"), ("night", "gold")]
FRESH_CS = [("honey", "smoke"), ("coffee", "garlic"), ("lemon", "rose")]
CS_PLUS, CS_MINUS, UNRELATED = "treat", "apple", "apple"
SEEDS = [1, 2, 3, 4]

full = load_weights(ROOT / "data/processed/brain_weights.npz", ROOT / "data/processed/neuron_index.parquet")
mb = build_mb_circuit(full, MEMORY)
m = load_memory_config(MEMORY, mb, receptor_types=full.cell_types)
rp = load_rate_params(MEMORY)
w, sim = rate_base(mb, m, rp.w0), rate_simulator(m, rp)


def S(seed):
    return SimSettings(seed=seed, deadline_s=3600.0)


def train(preset, seed, cs=CS_PLUS, csm=CS_MINUS):
    return run_protocol(ProtocolRequest(preset, cs, csm), w, m, {}, sim, S(seed))


def summ(name, vals, ok):
    n = sum(ok(v) for v in vals)
    print(f"{name}: n_in={n}/{len(vals)} min={min(vals):+.3f} max={max(vals):+.3f} vals={[round(v, 3) for v in vals]}", flush=True)


# 1 KC fraction
vals = []
for s in SEEDS:
    one = dataclasses.replace(S(s), trials=1, sim_ms=float(m.params["trial_ms"]))
    for word in KC_WORDS:
        out = sim(w, _merge(background(m), odor_inputs(word, m)), one)
        vals.append(float(np.mean(out.mean_hz[m.kc_rows] >= m.params["kc_threshold_hz"])))
summ("1 KC fraction (5 words x seeds 1-4)", vals, lambda v: 0.05 <= v <= 0.10)

# 2 naive
def naive(pairs, seeds):
    return [tpref(a, b, w, m, {}, sim, S(s))["expected_pi"] for s in seeds for a, b in pairs]
summ("2a naive gate pairs seeds1-4", naive(GATE_PAIRS, SEEDS), lambda v: abs(v) < 0.15)
summ("2b naive fresh pairs seeds0-4", naive(FRESH_PAIRS, range(5)), lambda v: abs(v) < 0.15)

# 3 / 4
app, av, ext, spec = [], [], [], []
ext_ok = 0
for s in SEEDS:
    a = train("appetitive", s)
    v = train("aversive", s)
    e = train("extinction", s)
    app.append(a["result"]["expected_pi"]); av.append(v["result"]["expected_pi"]); ext.append(e["result"]["expected_pi"])
    ext_ok += abs(ext[-1]) < abs(av[-1])
    assert not set(odor_code(UNRELATED, m.glomeruli)) & set(odor_code(CS_PLUS, m.glomeruli))
    before = tpref(UNRELATED, None, w, m, {}, sim, S(s))["expected_pi"]
    after = tpref(UNRELATED, None, w, m, {CS_PLUS: a["updated"]}, sim, S(s))["expected_pi"]
    spec.append(after - before)
summ("3a appetitive seeds1-4", app, lambda v: v > 0.2)
summ("3b aversive seeds1-4", av, lambda v: v < -0.2)
print(f"3c extinction |PI| < aversive |PI|: {ext_ok}/4; aversive={[round(x, 3) for x in av]} extinction={[round(x, 3) for x in ext]}", flush=True)
summ("4 specificity delta seeds1-4", spec, lambda v: abs(v) < 0.1)
fa = [train("appetitive", 0, c, d)["result"]["expected_pi"] for c, d in FRESH_CS]
fv = [train("aversive", 0, c, d)["result"]["expected_pi"] for c, d in FRESH_CS]
summ(f"3d appetitive fresh CS {FRESH_CS} seed0", fa, lambda v: v > 0.2)
summ("3e aversive fresh CS seed0", fv, lambda v: v < -0.2)
