import dataclasses
import threading
import time
from collections import OrderedDict
from typing import Callable, TypeVar

from flybrain import brain, brain_map, feelings, translator, words
from flybrain.models import StimulusPlan
from flybrain.readout import read
from flybrain.channels import INTENSITIES
from flybrain.stimulus import apply_floors, plan_to_inputs, settings_for

# Sensory adaptation: real fly receptors respond less to a stimulus that keeps repeating, and recover
# after a pause. The brain model has no such adaptation (each message is a fresh simulation), so the
# app models it at the input: a sense sent 2+ times in the last ADAPT_WINDOW_S arrives one level
# weaker, 4+ times two levels weaker. An app rule, not a fitted model; floors still apply after it.
ADAPT_WINDOW_S = 120.0

CACHE_SIZE = 64
T = TypeVar("T")


def _lean(rates):
    return dataclasses.replace(rates, trial_hz=None, bin_counts=None)


class FlyService:
    """Glue: translate -> simulate (one at a time, cached) -> read out."""

    def __init__(self, weights, config, settings, translate_fn=translator.translate,
                 simulate_fn=brain.simulate, clock=time.monotonic):
        self.weights = weights
        self.config = config
        self.settings = settings
        self._translate = translate_fn
        self._simulate = simulate_fn
        self._sim_lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._waiting = 0
        self._cache: OrderedDict = OrderedDict()  # guarded by _sim_lock
        self._clock = clock
        self._recent: dict = {}  # channel id -> times it was sent (adaptation); guarded by _adapt_lock
        self._adapt_lock = threading.Lock()
        # trial_hz is the whole-brain per-trial matrix (the Lab needs it, chat never does): drop it
        # so the cache and baseline don't hold ~N x trials floats each.
        self.baseline = _lean(simulate_fn(weights, {}, settings))

    def queue_position(self) -> int:
        with self._wait_lock:
            return self._waiting

    def run_exclusive(self, fn: Callable[[], T]) -> T:
        """Run fn holding the simulation lock (one simulation at a time: chat and Lab)."""
        with self._wait_lock:
            self._waiting += 1
        try:
            self._sim_lock.acquire()
        finally:
            with self._wait_lock:
                self._waiting -= 1
        try:
            return fn()
        finally:
            self._sim_lock.release()

    def talk(self, message: str) -> dict:
        try:
            plan = self._translate(message, self.config)
        except translator.TranslatorUnavailable:
            return self._response(StimulusPlan([], None), error="translator unavailable")
        plan = feelings.hear_if_silent(plan, self.config)
        return self._run(self._adapt(self._teachable(plan, message)))

    def stimulate(self, channels: list) -> dict:
        plan = StimulusPlan([tuple(c) for c in channels], None)
        for cid, _ in plan.channels:
            if cid not in self.config.channels:
                return self._response(plan, error=f"unknown channel: {cid}")
        plan = self._adapt(plan)
        # the bar shows the level actually sent, after adaptation and any floor
        plan.feelings = [(fid, feelings.CHIP_PERCENT[i]) for cid, i in plan.channels
                         if (fid := feelings.for_channel(self.config, cid))]
        return self._run(plan)

    # -- internals ---------------------------------------------------------

    def _adapt(self, plan: StimulusPlan) -> StimulusPlan:
        """Weaken senses repeated within ADAPT_WINDOW_S, then apply floors; record this send."""
        now = self._clock()
        with self._adapt_lock:
            weaker, repeats = [], {}
            for cid, level in plan.channels:
                times = [t for t in self._recent.get(cid, []) if now - t < ADAPT_WINDOW_S]
                self._recent[cid] = times + [now]
                steps = 0 if len(times) < 2 else 1 if len(times) < 4 else 2
                weaker.append((cid, INTENSITIES[max(0, INTENSITIES.index(level) - steps)]))
                repeats[cid] = len(times)
        sent = apply_floors(dataclasses.replace(plan, channels=weaker), self.config)
        asked = dict(plan.channels)
        sent.adapted = [{"id": cid, "from": asked[cid], "to": level, "repeats": repeats[cid]}
                        for cid, level in sent.channels if level != asked.get(cid, level)]
        return sent

    def _teachable(self, plan: StimulusPlan, message: str) -> StimulusPlan:
        """Keep an AI-suggested word only if it is in the message; list the words a person could teach."""
        text = words.norm_text(message)
        kept = {fid: w for fid, w in plan.feeling_words.items() if words.find(w, text) >= 0}
        can_teach = any(feelings.teaching(fid, pct) for fid, pct in plan.feelings)
        return dataclasses.replace(plan, feeling_words=kept, words=words.pick_list(message) if can_teach else [])

    def _response(self, plan, reading=None, sim_info=None, citations=None, notes=None,
                  error=None, activity=None) -> dict:
        return {
            "translation": {
                "channels": [{"id": c, "intensity": i} for c, i in plan.channels],
                "unmapped": plan.unmapped,
                "source": plan.source,
                "feelings": feelings.describe(plan, self.config),
                "words": plan.words,
                "adapted": plan.adapted,
            },
            "reading": reading,
            "sim_info": sim_info,
            "citations": citations or [],
            "notes": notes or [],
            "error": error,
            "activity": activity,  # brain map (flybrain.brain_map); None when nothing ran
        }

    def _run(self, plan: StimulusPlan) -> dict:
        plan = dataclasses.replace(plan, channels=sorted(set(plan.channels)))
        if not plan.channels:
            return self._response(plan)
        ids = {c for c, _ in plan.channels}
        comparison_plan = None
        if "bitter" in ids and ids & {"sugar", "water"}:
            comparison_plan = StimulusPlan([c for c in plan.channels if c[0] != "bitter"], None)

        def simulate():
            start = time.perf_counter()
            ran = []
            rates, act = self._rates(plan, ran)
            comparison = self._rates(comparison_plan, ran)[0] if comparison_plan else None
            reading = read(rates, self.baseline, self.config, self.weights, comparison)
            return reading, time.perf_counter() - start, settings_for(plan, self.config, self.settings), ran, act

        try:
            reading, wall, used, ran, act = self.run_exclusive(simulate)
        except Exception as e:  # incl. SimulationTimeout
            return self._response(plan, error=f"simulation failed: {e}")

        citations, notes = [], []
        for cid, _ in plan.channels:
            ch = self.config.channels[cid]
            citations.append(ch.citation)
            if ch.note:
                notes.append(ch.note)
        for b in reading.behaviors:
            if b["state"] != "none":
                citations.append(self.config.behaviors[b["id"]].citation)
        return self._response(
            plan,
            reading={"behaviors": reading.behaviors, "top_neurons": reading.top_neurons},
            sim_info={"trials": used.trials, "sim_ms": used.sim_ms,
                      "wall_s": round(wall, 2), "cached": not ran},
            citations=list(dict.fromkeys(citations)),
            notes=notes,
            activity=act,
        )

    def _rates(self, plan, ran: list):
        """Cached or simulated (rates, brain-map activity) for a plan. Caller holds _sim_lock.
        The cache keeps lean rates and the compact activity, never the full per-bin counts."""
        key = tuple(sorted(plan.channels))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        settings = settings_for(plan, self.config, self.settings)
        inputs = plan_to_inputs(plan, self.config, self.weights.index_of)
        rates = self._simulate(self.weights, inputs, settings)
        ran.append(key)
        entry = (_lean(rates), brain_map.activity(rates, self.baseline, inputs, settings.sim_ms, settings.trials))
        self._cache_put(key, entry)
        return entry

    def _cache_put(self, key, entry) -> None:
        self._cache[key] = entry
        self._cache.move_to_end(key)
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
