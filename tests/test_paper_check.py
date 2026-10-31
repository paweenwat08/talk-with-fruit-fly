"""Paper check (gate): the simulator + neuron IDs reproduce Shiu et al. 2024.

Slow tests load the real connectome and config. Run with:
    .venv/Scripts/python -m pytest tests/test_paper_check.py -m slow -v -s
"""
import time
from pathlib import Path

import numpy as np
import pytest

from flybrain.models import Behavior, Channel, Config, SimSettings, StimulusPlan
from flybrain.stimulus import plan_to_inputs, settings_for

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "processed" / "brain_weights.npz"
INDEX = ROOT / "data" / "processed" / "neuron_index.parquet"
CONFIG = ROOT / "config" / "channels.yaml"


def _channel(cid, ids, rates, max_trials=None, max_sim_ms=None):
    return Channel(id=cid, label=cid, emoji="", example="", meaning="",
                   root_ids=ids, rates_hz=rates, citation="toy",
                   max_trials=max_trials, max_sim_ms=max_sim_ms)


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


def test_plan_to_inputs_overlap_sums_rates():
    config = Config(
        channels={
            "a": _channel("a", [10, 20], {"low": 50.0, "med": 100.0, "high": 200.0}),
            "b": _channel("b", [20], {"low": 50.0, "med": 100.0, "high": 200.0}),
        },
        behaviors={}, disabled={},
    )
    plan = StimulusPlan(channels=[("a", "low"), ("b", "high")], unmapped=None)
    # independent Poisson inputs onto one neuron add (Shiu model.py: one PoissonInput each)
    assert plan_to_inputs(plan, config, {10: 0, 20: 1}) == {0: 50.0, 1: 250.0}


def test_plan_to_inputs_unknown_channel_raises():
    config = Config(channels={}, behaviors={}, disabled={})
    with pytest.raises(KeyError, match="nope"):
        plan_to_inputs(StimulusPlan(channels=[("nope", "high")], unmapped=None), config, {})


def test_settings_for_applies_tightest_caps():
    rates = {"low": 50.0, "med": 100.0, "high": 200.0}
    config = Config(
        channels={
            "free": _channel("free", [1], rates),
            "a": _channel("a", [2], rates, max_trials=4, max_sim_ms=800.0),
            "b": _channel("b", [3], rates, max_trials=6, max_sim_ms=300.0),
        },
        behaviors={}, disabled={},
    )
    base = SimSettings(trials=10, sim_ms=1000.0, seed=7)

    def plan(*ids):
        return StimulusPlan(channels=[(i, "high") for i in ids], unmapped=None)

    assert settings_for(plan("free"), config, base) == base
    assert settings_for(plan(), config, base) == base
    got = settings_for(plan("free", "a", "b"), config, base)
    assert (got.trials, got.sim_ms, got.seed, got.dt_ms) == (4, 300.0, 7, base.dt_ms)
    # caps never raise the base
    small = SimSettings(trials=2, sim_ms=100.0)
    assert settings_for(plan("a"), config, small) == small
    with pytest.raises(KeyError, match="nope"):
        settings_for(plan("nope"), config, base)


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
        # same inputs and settings the app will use for this plan
        key = tuple(pairs)
        if key not in runs:
            plan = StimulusPlan(channels=list(pairs), unmapped=None)
            inputs = plan_to_inputs(plan, config, weights.index_of)
            plan_settings = settings_for(plan, config, settings)
            t0 = time.perf_counter()
            rates = simulate(weights, inputs, plan_settings)
            runs[key] = (rates, time.perf_counter() - t0)
            print(f"\n[paper-check] run {key}: {plan_settings.trials} trials x "
                  f"{plan_settings.sim_ms:g} ms, {runs[key][1]:.2f} s")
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
def test_hearing_is_heard_without_startle(brain):
    """Hearing (every level is the same gentle rate) reaches the brain but triggers no behavior."""
    talk = brain["run"](("hearing", "high"))
    for bid, b in brain["config"].behaviors.items():
        hz, base = brain["report"]("hearing high", bid, talk)
        assert hz < base + b.threshold_hz, bid
    assert int((talk.mean_hz - brain["baseline"].mean_hz > 10).sum()) > 100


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
@pytest.mark.parametrize("channel", ["sugar", "antenna_touch", "looming"])
def test_speed(brain, channel):
    plan = StimulusPlan(channels=[(channel, "high")], unmapped=None)
    inputs = plan_to_inputs(plan, brain["config"], brain["weights"].index_of)
    settings = settings_for(plan, brain["config"], brain["settings"])
    t0 = time.perf_counter()
    brain["simulate"](brain["weights"], inputs, settings)
    elapsed = time.perf_counter() - t0
    print(f"\n[paper-check] {channel} high wall time: {elapsed:.2f} s "
          f"({settings.trials} trials x {settings.sim_ms:g} ms)")
    assert elapsed < 10.0, (
        f"{channel}-high run took {elapsed:.1f} s (limit 10 s); lower `trials` or `sim_ms` "
        "in the SimSettings defaults (flybrain/models.py), or set this channel's "
        "`max_trials` / `max_sim_ms` caps in config/channels.yaml"
    )
