"""Train the fly to answer: cue word + answer word pairs on the Lab's rate model (design
docs/superpowers/specs/2026-11-21-train-to-answer-design.md).

Training smells cue + option together: the right option with reward (PAM), wrong ones with
punishment (PPL1). Answering smells cue + each option; every fly picks the option with its
highest MBON drive, and the option most flies pick wins. The fly
memorises pairs; it doesn't understand them (about 10 pairs before memories interfere).
"""
import dataclasses
from dataclasses import dataclass

import numpy as np

from flybrain import tmaze
from flybrain.memory import WordMemory, effective_weights
from flybrain.odor import normalize_word, odor_inputs
from flybrain.plasticity import learn
from flybrain.protocol import _derive, _merge, background

MAX_ITEMS = 10
EPOCHS = 4
MAX_WRONG = 3
MEMORY_NAME = "<answers>"


@dataclass(frozen=True)
class AnswerItem:
    cue: str
    answer: str
    wrong: tuple[str, ...]

    @property
    def options(self) -> tuple[str, ...]:
        return (self.answer, *self.wrong)


def _word(value, what: str) -> str:
    try:
        word = normalize_word(value)
    except (ValueError, TypeError, AttributeError):
        raise ValueError(f"{what} must be a word of 1-30 characters (not only punctuation)") from None
    if any(c.isspace() for c in word):  # "นอน บิน" would silently train as one option
        raise ValueError(f"{what} must be one word (no spaces)")
    return word


def parse_items(raw) -> list[AnswerItem]:
    """Validate and normalise [{"cue", "answer", "wrong": [...]}]; ValueError with a readable message."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("Add at least 1 question")
    if len(raw) > MAX_ITEMS:
        raise ValueError(f"The fly can learn at most {MAX_ITEMS} questions")
    items, cues = [], set()
    for n, entry in enumerate(raw, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Question {n}: give a cue word and answers")
        cue = _word(entry.get("cue"), f"Question {n}: the cue")
        right = _word(entry.get("answer"), f"Question {n}: the right answer")
        wrong_raw = entry.get("wrong")
        if not isinstance(wrong_raw, list) or not 1 <= len(wrong_raw) <= MAX_WRONG:
            raise ValueError(f"Question {n}: give 1 to 3 wrong answers")
        wrong = tuple(_word(w, f"Question {n}: a wrong answer") for w in wrong_raw)
        options = (right, *wrong)
        if len(set(options)) != len(options):
            raise ValueError(f"Question {n}: the answers must all be different")
        if cue in options:
            raise ValueError(f"Question {n}: the cue can't also be an answer")
        if cue in cues:
            raise ValueError(f"The cue '{cue}' is used twice")
        cues.add(cue)
        items.append(AnswerItem(cue, right, wrong))
    return items


def total_trials(items) -> int:
    return EPOCHS * sum(len(it.options) for it in items)


def _pair(cue: str, option: str, mcfg) -> dict[int, float]:
    return _merge(odor_inputs(cue, mcfg), odor_inputs(option, mcfg))


def _weights(base, factors, mcfg):
    return effective_weights(base, [WordMemory(MEMORY_NAME, np.asarray(factors), 1.0)], mcfg)


def train_answers(items, base, mcfg, simulate_fn, settings, on_trial=None) -> np.ndarray:
    """Factors trained from an empty memory: EPOCHS shuffled passes over every (cue, option)."""
    p = mcfg.params
    factors = np.ones(len(mcfg.syn_pos))
    one = dataclasses.replace(settings, trials=1, sim_ms=float(p["trial_ms"]))
    teach = {"reward": {int(r): float(p["dan_rate_hz"]) for r in mcfg.pam_rows},
             "punishment": {int(r): float(p["dan_rate_hz"]) for r in mcfg.ppl1_rows}}
    bg = background(mcfg)
    rng = np.random.default_rng(settings.seed)
    pairs = [(it, opt) for it in items for opt in it.options]
    k = 0
    for _ in range(EPOCHS):
        for j in rng.permutation(len(pairs)):
            it, opt = pairs[j]
            signal = "reward" if opt == it.answer else "punishment"
            rates = simulate_fn(_weights(base, factors, mcfg), _merge(bg, _pair(it.cue, opt, mcfg), teach[signal]),
                                dataclasses.replace(one, seed=settings.seed + k))
            factors = learn(factors, rates.mean_hz, mcfg)
            if on_trial is not None:
                on_trial({"i": k, "cue": it.cue, "option": opt, "signal": signal})
            k += 1
    return factors


def answer(cue: str, options, base, mcfg, factors, simulate_fn, settings) -> dict:
    """The brain's pick among `options` for `cue`: {"cue", "winner", "counts", "n"}."""
    p = mcfg.params
    options = tuple(options)
    weights = _weights(base, factors, mcfg)
    bg = background(mcfg)
    drives = []
    for opt in options:
        arm = dataclasses.replace(settings, trials=int(p["test_trials"]), sim_ms=float(p["trial_ms"]),
                                  seed=_derive(settings.seed, "answer-arm", cue, opt))
        drives.append(tmaze.drive(simulate_fn(weights, _merge(bg, _pair(cue, opt, mcfg)), arm).trial_hz, mcfg))
    # Each fly gives the option its own brain drives most (ties: first listed). No T-maze walking
    # noise (beta): it was calibrated for word preferences hundreds of times larger than a trained
    # pair's margin, and would turn a clear, consistent brain preference into a near-random vote.
    picks = np.argmax(np.stack(drives), axis=0)            # (options, flies) -> option per fly
    counts = {opt: int(np.sum(picks == i)) for i, opt in enumerate(options)}
    winner = max(options, key=lambda o: counts[o])        # ties: the first option listed
    return {"cue": cue, "winner": winner, "counts": counts, "n": len(picks)}


def self_test(items, base, mcfg, factors, simulate_fn, settings) -> dict:
    out = []
    for it in items:
        res = answer(it.cue, it.options, base, mcfg, factors, simulate_fn, settings)
        out.append({"cue": it.cue, "answer": it.answer, "wrong": list(it.wrong), "winner": res["winner"],
                    "counts": res["counts"], "n": res["n"], "correct": res["winner"] == it.answer})
    return {"items": out, "score": {"correct": sum(r["correct"] for r in out), "total": len(out)}}
