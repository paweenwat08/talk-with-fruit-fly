"""Paper check (gate): the simulator + neuron IDs reproduce Shiu et al. 2024.

Slow tests load the real connectome and config. Run with:
    .venv/Scripts/python -m pytest tests/test_paper_check.py -m slow -v -s
"""
import time
from pathlib import Path

import numpy as np
import pytest

from flybrain.models import Behavior, Channel, Config, SimSettings, StimulusPlan
from flybrain.stimulus import plan_to_inputs

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "processed" / "brain_weights.npz"
INDEX = ROOT / "data" / "processed" / "neuron_index.parquet"
CONFIG = ROOT / "config" / "channels.yaml"


def _channel(cid, ids, rates):
    return Channel(id=cid, label=cid, emoji="", example="", meaning="",
                   root_ids=ids, rates_hz=rates, citation="toy")


def test_plan_to_inputs():
    config = Config(
        channels={
            "a": _channel("a", [10, 20], {"low": 50.0, "med": 100.0, "high": 200.0}),
            "b": _channel("b", [30], {"low": 5.0, "med": 15.0, "high": 25.0}),
        },
        behaviors={}, disabled={},
    )
    index_of = {10: 0, 20: 3, 30: 7}
    plan = StimulusPlan(channels=[("a", "high"), ("b", "low")], unmapped=None)
    assert plan_to_inputs(plan, config, index_of) == {0: 200.0, 3: 200.0, 7: 5.0}
    plan = StimulusPlan(channels=[("a", "med")], unmapped="tickle")
    assert plan_to_inputs(plan, config, index_of) == {0: 100.0, 3: 100.0}
    assert plan_to_inputs(StimulusPlan(channels=[], unmapped=None), config, index_of) == {}


def test_plan_to_inputs_overlap_takes_max():
    config = Config(
        channels={
            "a": _channel("a", [10, 20], {"low": 50.0, "med": 100.0, "high": 200.0}),
            "b": _channel("b", [20], {"low": 50.0, "med": 100.0, "high": 200.0}),
        },
        behaviors={}, disabled={},
    )
    plan = StimulusPlan(channels=[("a", "low"), ("b", "high")], unmapped=None)
    assert plan_to_inputs(plan, config, {10: 0, 20: 1}) == {0: 50.0, 1: 200.0}


def test_plan_to_inputs_unknown_channel_raises():
    config = Config(channels={}, behaviors={}, disabled={})
    with pytest.raises(KeyError, match="nope"):
        plan_to_inputs(StimulusPlan(channels=[("nope", "high")], unmapped=None), config, {})


# ---------------------------------------------------------------- real data

def _readout_hz(rates, behavior: Behavior, index_of) -> float:
    rows = [index_of[r] for item in behavior.readout for r in item["root_ids"]]
    return float(np.mean(rates.mean_hz[rows]))


@pytest.fixture(scope="module")
def brain():
    from flybrain.brain import simulate
    from flybrain.channels import load_config
    from flybrain.weights import load_weights

    if not (WEIGHTS.exists() and INDEX.exists()):
        pytest.skip("processed connectome not built")
    weights = load_weights(WEIGHTS, INDEX)
    config = load_config(CONFIG, weights.index_of)
    settings = SimSettings()
    baseline = simulate(weights, {}, settings)
    runs = {}

    def run(*pairs):
        key = tuple(pairs)
        if key not in runs:
            inputs = plan_to_inputs(StimulusPlan(channels=list(pairs), unmapped=None),
                                    config, weights.index_of)
            t0 = time.perf_counter()
            rates = simulate(weights, inputs, settings)
            runs[key] = (rates, time.perf_counter() - t0)
        return runs[key][0]

    def readout(rates, bid):
        return _readout_hz(rates, config.behaviors[bid], weights.index_of)

    def report(label, bid, rates):
        hz = readout(rates, bid)
        base = readout(baseline, bid)
        print(f"\n[paper-check] {label}: {bid} = {hz:.2f} Hz (baseline {base:.2f} Hz, "
              f"delta {hz - base:.2f} Hz)")
        return hz, base

    return {"weights": weights, "config": config, "settings": settings, "simulate": simulate,
            "baseline": baseline, "run": run, "readout": readout, "report": report,
            "runs": runs}


@pytest.mark.slow
def test_sugar_drives_mn9(brain):
    hz, base = brain["report"]("sugar high", "feeding", brain["run"](("sugar", "high")))
    assert hz > base + 10.0


@pytest.mark.slow
def test_bitter_suppresses_feeding(brain):
    sugar, _ = brain["report"]("sugar high", "feeding", brain["run"](("sugar", "high")))
    both, _ = brain["report"]("sugar high + bitter high", "feeding",
                              brain["run"](("sugar", "high"), ("bitter", "high")))
    assert both < sugar


@pytest.mark.slow
def test_antenna_touch_drives_adn1(brain):
    hz, base = brain["report"]("antenna_touch high", "antennal_grooming",
                               brain["run"](("antenna_touch", "high")))
    assert hz > base + 10.0


@pytest.mark.slow
def test_looming_reports(brain):
    """Informational only (spec success criterion 4): never fails."""
    try:
        rates = brain["run"](("looming", "high"))
        brain["report"]("looming high", "escape", rates)
        rows = [brain["weights"].index_of[r]
                for item in brain["config"].behaviors["escape"].readout for r in item["root_ids"]]
        print(f"[paper-check] looming high: GF per-neuron = {rates.mean_hz[rows].tolist()} Hz")
    except Exception as exc:  # informational test must not fail
        print(f"\n[paper-check] looming run could not report: {exc!r}")


@pytest.mark.slow
def test_speed(brain):
    inputs = plan_to_inputs(StimulusPlan(channels=[("sugar", "high")], unmapped=None),
                            brain["config"], brain["weights"].index_of)
    t0 = time.perf_counter()
    brain["simulate"](brain["weights"], inputs, brain["settings"])
    elapsed = time.perf_counter() - t0
    print(f"\n[paper-check] sugar high wall time: {elapsed:.2f} s "
          f"(settings {brain['settings']})")
    assert elapsed < 10.0, (
        f"sugar-high run took {elapsed:.1f} s (limit 10 s); lower `trials` or `sim_ms` "
        "in the SimSettings defaults (flybrain/models.py)"
    )
