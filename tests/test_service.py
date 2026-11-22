from conftest import with_feelings
import threading
import time

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from flybrain import translator
from flybrain.brain import SimulationTimeout
from flybrain.models import (Behavior, Channel, Config, FiringRates, SimSettings,
                             StimulusPlan, Weights)
from flybrain.service import FlyService

N = 12
IDS = np.arange(100, 100 + N, dtype=np.int64)


def _weights():
    return Weights(csr_matrix((N, N), dtype=np.float32), IDS,
                   [f"T{i}" for i in range(N)], {int(r): i for i, r in enumerate(IDS)})


def _ch(cid, root, note=None, **kw):
    return Channel(id=cid, label=cid, emoji="", example="", meaning="", root_ids=[root],
                   rates_hz={"low": 50.0, "med": 100.0, "high": 200.0},
                   citation=f"cite-{cid}", note=note, **kw)


def _config():
    b = Behavior(id="feeding", label="Feeding", region="proboscis",
                 readout=[{"name": "MN9", "root_ids": [100, 101]}],
                 threshold_hz=5.0, glow_full_hz=50.0, citation="cite-feeding",
                 suppressible=True)
    chans = {"sugar": _ch("sugar", 102), "water": _ch("water", 103),
             "bitter": _ch("bitter", 104),
             "looming": _ch("looming", 105, note="shortcut", max_trials=2, max_sim_ms=500.0),
             "antenna_touch": _ch("antenna_touch", 106, min_intensity="high")}
    return with_feelings(Config(channels=chans, behaviors={"feeding": b}, disabled={"x": "no"}))


class Sim:
    def __init__(self, delay=0.0, fail_first=False):
        self.calls = []
        self.delay = delay
        self.fail_first = fail_first
        self.active = 0
        self.overlap = False

    def __call__(self, weights, inputs, settings):
        self.active += 1
        if self.active > 1:
            self.overlap = True
        try:
            self.calls.append((dict(inputs), settings))
            if self.fail_first and len(self.calls) == 2:  # call 1 is the baseline
                raise SimulationTimeout("too slow")
            time.sleep(self.delay)
            a = np.zeros(N)
            if 102 - 100 in inputs:
                a[0] = a[1] = 25.0
            if 104 - 100 in inputs:
                a[0] = a[1] = a[0] * 0.2
            return FiringRates(a, np.ones(N), np.ones((N, 2), dtype=np.float32))
        finally:
            self.active -= 1


def _svc(sim, translate=None):
    plans = translate or (lambda text, config: StimulusPlan([("sugar", "high")], None))
    return FlyService(_weights(), _config(), SimSettings(), translate_fn=plans, simulate_fn=sim)


def test_talk_applies_intensity_floor():
    sim = Sim()
    svc = _svc(sim, lambda t, c: StimulusPlan([("antenna_touch", "low")], None))
    out = svc.talk("touch")
    assert out["translation"]["channels"] == [{"id": "antenna_touch", "intensity": "high"}]
    assert sim.calls[1][0] == {106 - 100: 200.0}


def test_stimulate_applies_intensity_floor():
    sim = Sim()
    out = _svc(sim).stimulate([("antenna_touch", "med")])
    assert out["translation"]["channels"] == [{"id": "antenna_touch", "intensity": "high"}]


def test_unmapped_skips_simulation():
    sim = Sim()
    svc = _svc(sim, lambda t, c: StimulusPlan([], "blah"))
    out = svc.talk("hi")
    assert len(sim.calls) == 1
    assert out["reading"] is None and out["sim_info"] is None and out["error"] is None
    assert out["translation"] == {"channels": [], "unmapped": "blah", "source": None, "feelings": [], "words": [], "adapted": []}


def test_cache_hit():
    sim = Sim()
    svc = _svc(sim)
    a = svc.talk("sugar")
    b = svc.talk("sugar")
    assert len(sim.calls) == 2
    assert a["sim_info"]["cached"] is False and b["sim_info"]["cached"] is True
    assert a["reading"] == b["reading"]
    assert a["translation"]["channels"] == [{"id": "sugar", "intensity": "high"}]
    assert "cite-sugar" in a["citations"] and "cite-feeding" in a["citations"]


def test_bitter_triggers_comparison_run():
    sim = Sim()
    svc = _svc(sim, lambda t, c: StimulusPlan([("sugar", "high"), ("bitter", "med")], None))
    out = svc.talk("x")
    assert len(sim.calls) == 3
    assert out["reading"]["behaviors"][0]["state"] == "suppressed"
    svc.talk("x")
    assert len(sim.calls) == 3


def test_bitter_alone_no_comparison():
    sim = Sim()
    svc = _svc(sim)
    svc.stimulate([("bitter", "low")])
    assert len(sim.calls) == 2


def test_translator_unavailable_error():
    def boom(t, c):
        raise translator.TranslatorUnavailable("no key")
    out = _svc(Sim(), boom).talk("x")
    assert out["error"] == "translator unavailable" and out["reading"] is None


def test_sim_failure_releases_lock():
    svc = _svc(Sim(fail_first=True))
    bad = svc.stimulate([("sugar", "low")])
    assert bad["error"].startswith("simulation failed:") and bad["reading"] is None
    ok = svc.stimulate([("sugar", "med")])
    assert ok["error"] is None and ok["reading"] is not None


def test_unknown_channel():
    sim = Sim()
    out = _svc(sim).stimulate([("nope", "low")])
    assert out["error"] == "unknown channel: nope" and out["reading"] is None
    assert len(sim.calls) == 1


def test_capped_settings_reported_and_notes():
    sim = Sim()
    out = _svc(sim).stimulate([("looming", "high")])
    assert out["sim_info"]["trials"] == 2 and out["sim_info"]["sim_ms"] == 500.0
    assert out["notes"] == ["shortcut"]


def test_cache_bounded():
    sim = Sim()
    svc = _svc(sim)
    for i in range(70):
        svc._cache[("k", i)] = None
        svc._cache_put(("k", i), None)
    assert len(svc._cache) == 64


def test_concurrent_requests_serialized():
    sim = Sim(delay=0.2)
    svc = _svc(sim)
    results = {}

    def run(name, ch):
        results[name] = svc.stimulate([(ch, "high")])

    ts = [threading.Thread(target=run, args=("a", "sugar")),
          threading.Thread(target=run, args=("b", "water"))]
    for t in ts:
        t.start()
    time.sleep(0.05)
    assert svc.queue_position() == 1
    for t in ts:
        t.join()
    assert not sim.overlap
    assert svc.queue_position() == 0
    assert results["a"]["translation"]["channels"][0]["id"] == "sugar"
    assert results["b"]["translation"]["channels"][0]["id"] == "water"
    assert results["a"]["reading"]["behaviors"][0]["state"] == "up"
    assert results["b"]["reading"]["behaviors"][0]["state"] == "none"


def test_run_exclusive_serializes():
    svc = _svc(Sim())
    state = {"active": 0, "overlap": False}

    def work(tag):
        state["active"] += 1
        state["overlap"] |= state["active"] > 1
        time.sleep(0.05)
        state["active"] -= 1
        return tag

    out = {}
    ts = [threading.Thread(target=lambda k=k: out.__setitem__(k, svc.run_exclusive(lambda: work(k))))
          for k in ("a", "b")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out == {"a": "a", "b": "b"}
    assert not state["overlap"]


def test_run_exclusive_counts_waiting():
    svc = _svc(Sim())
    hold, inside = threading.Event(), threading.Event()

    def first():
        inside.set()
        hold.wait(5)

    a = threading.Thread(target=lambda: svc.run_exclusive(first))
    a.start()
    assert inside.wait(5)
    b = threading.Thread(target=lambda: svc.run_exclusive(lambda: None))
    b.start()
    deadline = time.time() + 5
    while svc.queue_position() != 1 and time.time() < deadline:
        time.sleep(0.01)
    assert svc.queue_position() == 1
    hold.set()
    a.join()
    b.join()
    assert svc.queue_position() == 0


def test_cache_and_baseline_drop_whole_brain_trial_hz():
    svc = _svc(Sim())
    out = svc.talk("sugar")
    assert out["error"] is None and out["reading"] is not None
    assert svc.baseline.trial_hz is None
    assert svc._cache and all(r.trial_hz is None for r, _ in svc._cache.values())


def test_talk_reports_translation_source():
    svc = _svc(Sim(), lambda t, c: StimulusPlan([("antenna_touch", "low")], None, source="qwen3:8b (local, Ollama)"))
    out = svc.talk("blow")
    assert out["translation"]["source"] == "qwen3:8b (local, Ollama)"
    assert out["translation"]["channels"] == [{"id": "antenna_touch", "intensity": "high"}]


def test_unmapped_reports_source():
    out = _svc(Sim(), lambda t, c: StimulusPlan([], "nope", source="keywords")).talk("hi")
    assert out["translation"]["source"] == "keywords"


def test_stimulate_and_unavailable_have_no_source():
    def boom(t, c):
        raise translator.TranslatorUnavailable("no key")
    assert _svc(Sim()).stimulate([("sugar", "low")])["translation"]["source"] is None
    assert _svc(Sim(), boom).talk("x")["translation"]["source"] is None


# -- feelings (feeling layer, part 1) ----------------------------------------------

def test_chip_feeling_matches_level():
    out = _svc(Sim()).stimulate([("looming", "high")])
    assert out["translation"]["feelings"] == [
        {"id": "fear", "label": "Fear", "percent": 85, "sends": "looming · high"}]


def test_floor_shows_level_actually_sent():
    plan = StimulusPlan([("antenna_touch", "low")], None, feelings=[("touch", 20)])
    out = _svc(Sim(), lambda t, c: plan).talk("a light touch")
    assert out["translation"]["feelings"][0]["sends"] == "antenna_touch · high"


def test_feelings_only_skips_simulation():
    sim = Sim()
    plan = StimulusPlan([], None, feelings=[("hunger", 85), ("sweet", 10)])
    out = _svc(sim, lambda t, c: plan).talk("I'm starving")
    assert len(sim.calls) == 1  # the baseline only
    assert out["reading"] is None and out["error"] is None
    assert out["translation"]["unmapped"] is None
    assert out["translation"]["feelings"] == [
        {"id": "hunger", "label": "Hunger", "percent": 85, "sends": None},
        {"id": "sweet", "label": "Sweet craving", "percent": 10, "sends": "not sent (under 15%)"}]


def test_talk_keeps_real_word_drops_invented():
    plan = StimulusPlan([], None, feelings=[("bad", 85), ("good", 60)], feeling_words={"bad": "die", "good": "pizza"})
    out = _svc(Sim(), lambda t, c: plan).talk("Your friends DIE")
    teach = {f["id"]: f["teach"] for f in out["translation"]["feelings"]}
    assert teach["bad"]["word"] == "die" and teach["good"]["word"] is None
    assert out["translation"]["words"] == ["your", "friends", "die"]


def test_two_teach_rows():
    plan = StimulusPlan([], None, feelings=[("bad", 85), ("good", 60)], feeling_words={"bad": "die", "good": "friends"})
    out = _svc(Sim(), lambda t, c: plan).talk("friends die")
    assert [f["teach"]["word"] for f in out["translation"]["feelings"]] == ["die", "friends"]


def test_no_teach_no_words():
    plan = StimulusPlan([("looming", "high")], None, feelings=[("fear", 80)])
    out = _svc(Sim(), lambda t, c: plan).talk("a shadow")
    assert out["translation"]["words"] == []


def test_chip_bar_matches_floored_level():
    out = _svc(Sim()).stimulate([("antenna_touch", "low")])
    assert out["translation"]["feelings"] == [
        {"id": "touch", "label": "Touch", "percent": 85, "sends": "antenna_touch · high"}]


# -- brain map activity ------------------------------------------------------------------

class BinSim(Sim):
    """Sim that also returns 50 ms bins, like the real simulator."""

    def __call__(self, weights, inputs, settings):
        r = super().__call__(weights, inputs, settings)
        bins = np.zeros((N, 2), dtype=np.uint16)
        bins[:, 0] = (r.mean_hz > 0) * 3
        return FiringRates(r.mean_hz, r.std_hz, r.trial_hz, bins)


def test_reply_has_activity():
    out = _svc(BinSim()).talk("sugar")
    act = out["activity"]
    assert act["n_active"] == 2 and act["trials"] == SimSettings().trials
    assert act["sim_ms"] == SimSettings().sim_ms


def test_cached_repeat_keeps_activity():
    svc = _svc(BinSim())
    a = svc.talk("sugar")
    b = svc.talk("sugar")
    assert b["sim_info"]["cached"] is True and b["activity"] == a["activity"]


def test_cache_drops_bins_keeps_compact_activity():
    svc = _svc(BinSim())
    svc.talk("sugar")
    rates, act = next(iter(svc._cache.values()))
    assert rates.bin_counts is None and act["n_active"] == 2
    assert svc.baseline.bin_counts is None


def test_no_channels_activity_null():
    out = _svc(BinSim(), lambda t, c: StimulusPlan([], "nothing")).talk("x")
    assert out["activity"] is None


def test_sim_without_bins_activity_null():
    assert _svc(Sim()).talk("sugar")["activity"] is None


def test_bitter_comparison_map_is_main_plan():
    sim = BinSim()
    svc = _svc(sim, lambda t, c: StimulusPlan([("sugar", "high"), ("bitter", "med")], None))
    out = svc.talk("x")
    from flybrain.brain_map import activity
    import base64
    inputs = np.frombuffer(base64.b64decode(out["activity"]["inputs"]), "<u4")
    assert set(inputs) == {2, 4}  # sugar row 2 and bitter row 4: the main plan, not the comparison


# -- every translator: a message with no sense is a voice (hearing) ----------------

def _hearing_svc(plan):
    cfg = _config()
    cfg = with_feelings(Config(channels=dict(cfg.channels, hearing=_ch("hearing", 107)),
                               behaviors=cfg.behaviors, disabled={}))
    return FlyService(_weights(), cfg, SimSettings(), translate_fn=lambda t, c: plan, simulate_fn=Sim())


def test_unmapped_from_ai_goes_to_hearing():
    out = _hearing_svc(StimulusPlan([], "no sensory channel for this", source="qwen3:8b")).talk("มีแฟนมั้ย")
    assert out["translation"]["channels"] == [{"id": "hearing", "intensity": "med"}]
    assert out["translation"]["unmapped"] is None and out["translation"]["source"] == "qwen3:8b"
    assert out["reading"] is not None


def test_feelings_only_from_ai_also_hears():
    out = _hearing_svc(StimulusPlan([], None, feelings=[("hunger", 85)], source="Claude")).talk("หิวข้าวมั้ย")
    assert out["translation"]["channels"] == [{"id": "hearing", "intensity": "med"}]
    assert [f["id"] for f in out["translation"]["feelings"]] == ["hunger", "voice"]


def test_plan_with_a_sense_is_left_alone():
    out = _hearing_svc(StimulusPlan([("sugar", "low")], None)).talk("honey")
    assert out["translation"]["channels"] == [{"id": "sugar", "intensity": "low"}]


# -- sensory adaptation: the same sense, repeated within a short window, arrives weaker -------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _adapt_svc(clock):
    return FlyService(_weights(), _config(), SimSettings(), simulate_fn=Sim(), clock=clock,
                      translate_fn=lambda t, c: StimulusPlan([("sugar", "high")], None))


def _sent(out):
    return [(c["id"], c["intensity"]) for c in out["translation"]["channels"]]


def test_repeating_a_sense_weakens_it():
    clock = Clock()
    svc = _adapt_svc(clock)
    outs = []
    for _ in range(5):
        outs.append(svc.stimulate([("sugar", "high")]))
        clock.t += 10
    assert [_sent(o) for o in outs] == [[("sugar", "high")], [("sugar", "high")], [("sugar", "med")],
                                        [("sugar", "med")], [("sugar", "low")]]
    assert outs[0]["translation"]["adapted"] == []
    assert outs[2]["translation"]["adapted"] == [{"id": "sugar", "from": "high", "to": "med", "repeats": 2}]


def test_adaptation_recovers_after_a_pause():
    clock = Clock()
    svc = _adapt_svc(clock)
    for _ in range(3):
        svc.stimulate([("sugar", "high")])
    clock.t += 121
    assert _sent(svc.stimulate([("sugar", "high")])) == [("sugar", "high")]


def test_adaptation_is_per_sense_and_applies_to_talk():
    clock = Clock()
    svc = _adapt_svc(clock)
    svc.talk("honey")
    svc.talk("honey")
    assert _sent(svc.stimulate([("water", "high")])) == [("water", "high")]
    assert _sent(svc.talk("honey")) == [("sugar", "med")]


def test_floor_still_applies_after_adaptation():
    clock = Clock()
    svc = _adapt_svc(clock)
    for _ in range(4):
        out = svc.stimulate([("antenna_touch", "high")])
    assert _sent(out) == [("antenna_touch", "high")]  # its floor: weaker input would not register
    assert out["translation"]["adapted"] == []
