"""Feelings: the visible middle layer between a message and the fly's senses.

A translator names feelings with a strength (percent); this module checks them against the fixed
list (config/feelings.yaml) and turns each into the sense it sends, if any. The fly never sees a
feeling, only the senses derived here."""
import dataclasses
import math
from pathlib import Path

import yaml

from flybrain.models import Config, Feeling, StimulusPlan
from flybrain.odor import normalize_word

MIN_SENT = 15                 # weaker feelings are shown but not sent
KEYWORD_PERCENT = 50          # the keyword translator can't tell strength
CHIP_PERCENT = {"low": 25, "med": 55, "high": 85}  # a chip's level, as a bar
_LEVELS = ((70, "high"), (40, "med"), (MIN_SENT, "low"))
_ORDER = {"low": 0, "med": 1, "high": 2}
TEACH_SIGNAL = {"good": "reward", "bad": "punishment"}  # feeling -> Lab teaching signal
TEACH_PAIRINGS = {"low": 2, "med": 4, "high": 6}

__all__ = ["Feeling", "MIN_SENT", "KEYWORD_PERCENT", "CHIP_PERCENT", "load_feelings", "clean", "level",
           "to_channels", "for_channel", "hear_if_silent", "describe"]


def load_feelings(path, channel_ids) -> dict[str, Feeling]:
    """The feeling list; a channel that isn't a known channel id, or a repeated id, is an error."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: dict[str, Feeling] = {}
    for entry in data.get("feelings") or []:
        fid = entry.get("id")
        channel = entry.get("channel")
        if not fid or not entry.get("label") or not entry.get("meaning"):
            raise ValueError(f"feeling {fid!r} needs id, label and meaning")
        if fid in out:
            raise ValueError(f"feeling '{fid}' is listed twice")
        if channel is not None and channel not in channel_ids:
            raise ValueError(f"feeling '{fid}' sends unknown channel '{channel}'")
        cap = entry.get("max_level")
        if cap is not None and cap not in _ORDER:
            raise ValueError(f"feeling '{fid}' has max_level {cap!r}, not low/med/high")
        out[fid] = Feeling(fid, entry["label"], entry["meaning"], channel, cap, entry.get("keywords") or {})
    return out


def clean(items, config: Config) -> list[tuple[str, int]]:
    """Known feelings with a numeric percent (rounded, clamped to 0-100; 0 means absent), one per id
    (the higher kept), strongest first. Anything else is dropped."""
    best: dict[str, int] = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        fid, pct = item.get("id"), item.get("percent")
        if not isinstance(fid, str) or fid not in config.feelings:
            continue
        if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not math.isfinite(pct):
            continue
        pct = max(0, min(100, round(pct)))
        if pct == 0:  # "not at all" (schema-bound models often list every feeling at 0)
            continue
        best[fid] = max(pct, best.get(fid, pct))
    return sorted(best.items(), key=lambda kv: -kv[1])


def level(percent: int) -> str | None:
    for floor, name in _LEVELS:
        if percent >= floor:
            return name
    return None


def to_channels(felt, config: Config) -> list[tuple[str, str]]:
    """The senses the feelings send: one per channel, the stronger feeling's level wins (each
    feeling's level first capped at its max_level)."""
    out: dict[str, str] = {}
    for fid, pct in felt:
        f = config.feelings.get(fid)
        lv = level(pct)
        if f is None or f.channel is None or lv is None:
            continue
        if f.max_level and _ORDER[lv] > _ORDER[f.max_level]:
            lv = f.max_level
        if f.channel not in out or _ORDER[lv] > _ORDER[out[f.channel]]:
            out[f.channel] = lv
    return list(out.items())


def for_channel(config: Config, channel_id: str) -> str | None:
    return next((f.id for f in config.feelings.values() if f.channel == channel_id), None)


def hear_if_silent(plan: StimulusPlan, config: Config, level: str = "med") -> StimulusPlan:
    """Talking to the fly is sound at its antennae: a plan that sends no sense goes to hearing.
    Runs after every translator, so AI and keyword translators behave the same."""
    if plan.channels or "hearing" not in config.channels:
        return plan
    pct = KEYWORD_PERCENT if level == "med" else CHIP_PERCENT[level]
    fid = for_channel(config, "hearing")
    return dataclasses.replace(plan, channels=[("hearing", level)], unmapped=None,
                               feelings=plan.feelings + ([(fid, pct)] if fid else []))


def describe(plan: StimulusPlan, config: Config) -> list[dict]:
    """One bar per feeling; `sends` names the level actually in the plan (after any floors)."""
    sent = dict(plan.channels)
    out = []
    for fid, pct in plan.feelings:
        f = config.feelings.get(fid)
        if f is None:
            continue
        if f.channel is None:
            sends = None
        elif f.channel in sent:
            sends = f"{f.channel} · {sent[f.channel]}"
        else:
            sends = f"not sent (under {MIN_SENT}%)"
        item = {"id": fid, "label": f.label, "percent": pct, "sends": sends}
        teach = teaching(fid, pct)
        if teach:
            item["teach"] = {"word": plan.feeling_words.get(fid), **teach}
        out.append(item)
    return out


def clean_words(items, felt) -> dict[str, str]:
    """The word the AI says carries each kept Good/Bad feeling (normalized); others are ignored."""
    kept = {fid for fid, _ in felt}
    out: dict[str, str] = {}
    for item in items or []:
        if not isinstance(item, dict) or item.get("id") not in TEACH_SIGNAL or item.get("id") not in kept:
            continue
        word = item.get("word")
        if not isinstance(word, str) or len(word.split()) != 1:  # one word, as the prompt asks
            continue
        try:
            out[item["id"]] = normalize_word(word)  # the Lab's own cleaning: "Die!" -> "die"
        except ValueError:
            continue
    return out


def teaching(feeling_id: str, percent: int) -> dict | None:
    """How a Good/Bad feeling teaches the fly in the Lab: {"signal", "pairings"}, or None."""
    lv = level(percent)
    if feeling_id not in TEACH_SIGNAL or lv is None:
        return None
    return {"signal": TEACH_SIGNAL[feeling_id], "pairings": TEACH_PAIRINGS[lv]}
