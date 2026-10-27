import json

import numpy as np
from scipy.sparse import csr_matrix

from flybrain.models import Behavior, Config, FiringRates, Weights
from flybrain.readout import read

N = 12
IDS = np.arange(100, 100 + N, dtype=np.int64)


def _weights():
    return Weights(
        matrix=csr_matrix((N, N), dtype=np.float32),
        root_ids=IDS,
        cell_types=[f"T{i}" for i in range(N)],
        index_of={int(r): i for i, r in enumerate(IDS)},
    )


def _config(suppressible=True):
    b = Behavior(
        id="feeding", label="Feeding", region="proboscis",
        readout=[{"name": "MN9", "root_ids": [100, 101]}],
        threshold_hz=5.0, glow_full_hz=50.0, citation="x", suppressible=suppressible,
    )
    return Config(channels={}, behaviors={"feeding": b}, disabled={})


def _rates(vals):
    a = np.zeros(N)
    for i, v in vals.items():
        a[i] = v
    return FiringRates(mean_hz=a, std_hz=np.ones(N))


def test_up_state_and_glow():
    r = read(_rates({0: 25, 1: 25}), _rates({}), _config(), _weights())
    b = r.behaviors[0]
    assert b["state"] == "up"
    assert b["glow"] == 0.5
    assert b["readout"][0] == {"name": "MN9", "rate_hz": 25.0, "std_hz": 1.0, "baseline_hz": 0.0}
    json.dumps({"b": r.behaviors, "t": r.top_neurons})


def test_below_threshold_none():
    r = read(_rates({0: 4, 1: 4}), _rates({}), _config(), _weights())
    assert r.behaviors[0]["state"] == "none"
    assert r.behaviors[0]["glow"] == 0.0


def test_suppressed():
    r = read(_rates({0: 10, 1: 10}), _rates({0: 10, 1: 10}), _config(), _weights(),
             comparison=_rates({0: 40, 1: 40}))
    b = r.behaviors[0]
    assert b["state"] == "suppressed"
    assert b["glow"] == 0.6


def test_non_suppressible_never_suppressed():
    r = read(_rates({0: 10, 1: 10}), _rates({0: 10, 1: 10}), _config(suppressible=False),
             _weights(), comparison=_rates({0: 40, 1: 40}))
    b = r.behaviors[0]
    assert b["state"] == "none"
    assert b["glow"] == 0.0


def test_top_neurons_sorted_and_capped():
    rates = _rates({i: 10 * (i + 1) for i in range(N)})
    r = read(rates, _rates({}), _config(), _weights())
    assert len(r.top_neurons) == 10
    deltas = [abs(t["delta_hz"]) for t in r.top_neurons]
    assert deltas == sorted(deltas, reverse=True)
    # string, so 64-bit root IDs survive JSON.parse in the browser
    assert r.top_neurons[0]["root_id"] == "111"
    assert r.top_neurons[0]["cell_type"] == "T11"
    assert type(r.top_neurons[0]["root_id"]) is str
