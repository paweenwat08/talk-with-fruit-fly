"""Fly-lab experiment protocols: training trials, then a T-maze test (spec §6-§7)."""
import dataclasses
from dataclasses import dataclass

import numpy as np

from flybrain.memory import WordMemory, effective_weights
from flybrain.models import SimSettings, StimulusPlan, Weights
from flybrain.odor import normalize_word, odor_inputs
from flybrain.plasticity import extinguish, learn
from flybrain.stimulus import plan_to_inputs
from flybrain import tmaze

PRESETS = ("naive", "appetitive", "aversive", "extinction", "custom")
SIGNALS = ("reward", "punishment")
MODES = ("optogenetic", "natural")
PRESET_SIGNAL = {"appetitive": "reward", "aversive": "punishment", "extinction": "punishment"}
NO_EFFECT_PI = 0.1  # |PI| below this reads as "no clear preference"


class SameWordError(ValueError):
    """CS+ and CS- are the same word after normalisation."""


@dataclass
class ProtocolRequest:
    preset: str  # naive | appetitive | aversive | extinction | custom
    cs_plus: str
    cs_minus: str | None = None
    signal: str = "reward"  # reward | punishment
    mode: str = "optogenetic"  # optogenetic | natural
    pairings: int = 6
    extinction: int = 6

    def validate(self) -> "ProtocolRequest":
        """Normalise words in place, apply the preset's signal; raise ValueError / SameWordError."""
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset: {self.preset!r}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode: {self.mode!r}")
        self.signal = PRESET_SIGNAL.get(self.preset, self.signal)
        if self.signal not in SIGNALS:
            raise ValueError(f"unknown signal: {self.signal!r}")
        for name, lo in (("pairings", 1), ("extinction", 0)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= 12:
                raise ValueError(f"{name} must be an integer in {lo}-12, got {v!r}")
        self.cs_plus = normalize_word(self.cs_plus)
        if self.cs_minus is not None:
            self.cs_minus = normalize_word(self.cs_minus)
            if self.cs_minus == self.cs_plus:
                raise SameWordError("CS+ and CS- are the same word")
        return self

    def structure(self) -> tuple[int, int]:
        """(n pairings, m extinction trials) for this preset."""
        if self.preset == "naive":
            return 0, 0
        if self.preset in ("appetitive", "aversive"):
            return self.pairings, 0
        return self.pairings, self.extinction  # extinction, custom


def _merge(*dicts: dict) -> dict[int, float]:
    """Sum rates of overlapping rows (independent Poisson inputs add, as in plan_to_inputs)."""
    out: dict[int, float] = {}
    for d in dicts:
        for k, v in d.items():
            out[int(k)] = out.get(int(k), 0.0) + float(v)
    return out


def _test_settings(settings: SimSettings, mcfg, seed: int) -> SimSettings:
    p = mcfg.params
    return dataclasses.replace(settings, trials=int(p["test_trials"]), sim_ms=float(p["trial_ms"]), seed=seed)


def _test_drive(word, weights, mcfg, simulate_fn, settings, seed) -> np.ndarray:
    """One T-maze arm: test_trials flies smelling `word` (None = air, no input)."""
    inputs = {} if word is None else odor_inputs(word, mcfg)
    rates = simulate_fn(weights, inputs, _test_settings(settings, mcfg, seed))
    return tmaze.drive(rates.trial_hz, mcfg)


def test_preference(word_a: str, word_b: str | None, base: Weights, mcfg,
                    memories: dict, simulate_fn, settings: SimSettings) -> dict:
    """T-maze A vs B (or air) on the effective weights of `memories`."""
    a = normalize_word(word_a)
    b = None if word_b is None else normalize_word(word_b)
    weights = effective_weights(base, list(memories.values()), mcfg)
    da = _test_drive(a, weights, mcfg, simulate_fn, settings, settings.seed)
    db = _test_drive(b, weights, mcfg, simulate_fn, settings, settings.seed + 1)
    return {**tmaze.preference(da, db, mcfg.params["beta"], settings.seed), "a": a, "b": b}


test_preference.__test__ = False  # not a pytest test despite the name


def _interpretation(a: str, b: str | None, pi: float) -> str:
    other = "air" if b is None else f"'{b}'"
    if abs(pi) < NO_EFFECT_PI:
        return f"Flies showed no clear preference between '{a}' and {other} (PI {pi:+.2f})"
    verb = "approached" if pi > 0 else "avoided"
    return f"Flies {verb} '{a}' over {other} (PI {pi:+.2f})"


def run_protocol(req: ProtocolRequest, base: Weights, mcfg, memories: dict, simulate_fn,
                 settings: SimSettings, channels_cfg=None, on_trial=None) -> dict:
    """Run training trials then the T-maze test. Never mutates `memories`.

    Trial seeds are settings.seed + trial index, so a protocol is reproducible.
    Raises whatever simulate_fn raises; nothing is returned (or persisted) then.
    """
    req.validate()
    p = mcfg.params
    n, m = req.structure()
    if req.mode == "natural" and n > 0 and channels_cfg is None:
        raise ValueError("natural mode needs the channels config")

    cs = req.cs_plus
    start = memories.get(cs)
    factors = (np.ones(len(mcfg.syn_pos)) if start is None
               else np.array(start.factors, dtype=np.float64, copy=True))
    scale = 1.0 if start is None else start.scale
    others = [mem for w, mem in memories.items() if w != cs]

    def weights_now():
        return effective_weights(base, others + [WordMemory(cs, factors, scale)], mcfg)

    dan_rows = mcfg.pam_rows if req.signal == "reward" else mcfg.ppl1_rows
    if req.mode == "optogenetic":
        teach = {int(r): float(p["dan_rate_hz"]) for r in dan_rows}
    elif n > 0:
        plan = StimulusPlan([(mcfg.natural[req.signal], "high")], None)
        teach = plan_to_inputs(plan, channels_cfg, base.index_of)
    trial_settings = dataclasses.replace(settings, trials=1, sim_ms=float(p["trial_ms"]))

    trials: list[dict] = []

    def record(kind, word, signal=None, dan_hz=None, flag=None):
        entry = {"i": len(trials), "kind": kind, "word": word, "signal": signal,
                 "dan_hz": dan_hz, "flag": flag}
        trials.append(entry)
        if on_trial is not None:
            on_trial(entry)

    def train(kind, word, inputs):
        rates = simulate_fn(weights_now(), inputs,
                            dataclasses.replace(trial_settings, seed=settings.seed + len(trials)))
        dan_hz = float(np.mean(rates.mean_hz[dan_rows])) if len(dan_rows) else 0.0
        weak = kind == "pair" and req.mode == "natural" and dan_hz < p["dan_min_hz"]
        record(kind, word, req.signal if kind == "pair" else None, dan_hz,
               "weak_dopamine" if weak else None)
        return rates

    for _ in range(n):
        rates = train("pair", cs, _merge(odor_inputs(cs, mcfg), teach))
        factors = learn(factors, rates.mean_hz, mcfg)
        if req.cs_minus is not None:
            train("cs_minus", req.cs_minus, odor_inputs(req.cs_minus, mcfg))  # changes nothing
    for _ in range(m):
        rates = train("extinction", cs, odor_inputs(cs, mcfg))
        factors = extinguish(factors, rates.mean_hz, mcfg)

    # --- T-maze test: CS+, CS- (if any), air ------------------------------------
    test_weights = weights_now() if n > 0 else effective_weights(base, list(memories.values()), mcfg)
    drives = {}
    for word in dict.fromkeys([cs, req.cs_minus, None]):
        drives[word] = _test_drive(word, test_weights, mcfg, simulate_fn, settings,
                                   settings.seed + len(trials))
        record("test", word)
    beta = p["beta"]
    main = tmaze.preference(drives[cs], drives[req.cs_minus], beta, settings.seed)
    vs_air = (main if req.cs_minus is None
              else tmaze.preference(drives[cs], drives[None], beta, settings.seed + 1))

    result = {
        **main,
        "a": cs,
        "b": req.cs_minus,
        "interpretation": _interpretation(cs, req.cs_minus, main["pi"]),
        "pi_vs_air": vs_air["pi"],
        "params": {
            "eta": p["eta"], "epsilon": p["epsilon"], "beta": beta,
            "odor_rate_hz": p["odor_rate_hz"], "dan_rate_hz": p["dan_rate_hz"],
            "mode": req.mode, "signal": req.signal if n > 0 else None, "n": n, "m": m,
        },
    }
    updated = WordMemory(cs, factors, scale) if n > 0 else None
    return {"trials": trials, "result": result, "updated": updated}
