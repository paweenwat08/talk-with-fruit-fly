import logging
from pathlib import Path

import yaml

from flybrain.models import Behavior, Channel, Config

log = logging.getLogger(__name__)

CHANNEL_KEYS = ("label", "emoji", "example", "meaning", "root_ids", "rates_hz", "citation")
BEHAVIOR_KEYS = ("label", "region", "readout", "threshold_hz", "glow_full_hz", "citation")
REGIONS = ("proboscis", "antennae", "wings", "legs")
INTENSITIES = ("low", "med", "high")
KEYWORD_LANGS = ("en", "th")


def _require(kind: str, eid: str, entry, keys) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{kind} '{eid}' must be a mapping")
    missing = [k for k in keys if k not in entry]
    if missing:
        raise ValueError(f"{kind} '{eid}' is missing required key(s): {', '.join(missing)}")


def _problem(ids: list[int], index_of: dict[int, int]) -> str | None:
    if not ids:
        return "no root IDs listed"
    absent = [i for i in ids if i not in index_of]
    if absent:
        return f"{len(absent)} root ID(s) not in neuron index: {', '.join(map(str, absent))}"
    return None


def _cap(cid: str, entry: dict, key: str, kind: type):
    value = entry.get(key)
    if value is None:
        return None
    ok = (not isinstance(value, bool) and isinstance(value, (int, float))
          and value > 0 and (kind is float or float(value).is_integer()))
    if not ok:
        raise ValueError(f"channel '{cid}' {key} must be a positive {kind.__name__}, got {value!r}")
    return kind(value)


def _chip_intensity(cid: str, entry: dict) -> str:
    value = entry.get("chip_intensity", "med")
    if value not in INTENSITIES:
        raise ValueError(f"channel '{cid}' chip_intensity must be one of {INTENSITIES}, got {value!r}")
    return value


def _min_intensity(cid: str, entry: dict) -> str | None:
    value = entry.get("min_intensity")
    if value is not None and value not in INTENSITIES:
        raise ValueError(f"channel '{cid}' min_intensity must be one of {INTENSITIES}, got {value!r}")
    return value


def _word_lists(what: str, value) -> dict:
    value = value or {}
    ok = isinstance(value, dict) and all(
        lang in KEYWORD_LANGS and isinstance(words, list) and all(isinstance(w, str) for w in words)
        for lang, words in value.items())
    if not ok:
        raise ValueError(f"{what} must map {KEYWORD_LANGS} to lists of strings, got {value!r}")
    return {lang: list(words) for lang, words in value.items()}


def _keywords(cid: str, entry: dict) -> dict:
    return _word_lists(f"channel '{cid}' keywords", entry.get("keywords"))


def _suppressible(bid: str, entry: dict) -> bool:
    value = entry.get("suppressible", False)
    if not isinstance(value, bool):
        raise ValueError(f"behavior '{bid}' suppressible must be true or false, got {value!r}")
    return value


def load_config(path: Path, index_of: dict[int, int]) -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    channels, behaviors, disabled = {}, {}, {}

    for cid, e in (raw.get("channels") or {}).items():
        _require("channel", cid, e, CHANNEL_KEYS)
        rates = e["rates_hz"]
        if not isinstance(rates, dict) or set(rates) != {"low", "med", "high"}:
            raise ValueError(f"channel '{cid}' rates_hz must have exactly low/med/high")
        ch = Channel(
            id=cid, label=e["label"], emoji=e["emoji"], example=e["example"],
            meaning=e["meaning"], root_ids=[int(i) for i in e["root_ids"] or []],
            rates_hz={k: float(v) for k, v in rates.items()},
            citation=e["citation"], note=e.get("note"),
            max_trials=_cap(cid, e, "max_trials", int),
            max_sim_ms=_cap(cid, e, "max_sim_ms", float),
            chip_intensity=_chip_intensity(cid, e),
            min_intensity=_min_intensity(cid, e),
            keywords=_keywords(cid, e),
        )
        reason = _problem(ch.root_ids, index_of)
        if reason:
            log.warning("channel %s disabled: %s", cid, reason)
            disabled[cid] = reason
        else:
            channels[cid] = ch

    for bid, e in (raw.get("behaviors") or {}).items():
        _require("behavior", bid, e, BEHAVIOR_KEYS)
        if e["region"] not in REGIONS:
            raise ValueError(f"behavior '{bid}' region must be one of {REGIONS}")
        readout, empty = [], []
        for item in e["readout"] or []:
            _require("behavior readout", bid, item, ("name", "root_ids"))
            readout.append({"name": item["name"], "root_ids": [int(i) for i in item["root_ids"] or []]})
            if not readout[-1]["root_ids"]:
                empty.append(str(item["name"]))
        b = Behavior(
            id=bid, label=e["label"], region=e["region"], readout=readout,
            threshold_hz=float(e["threshold_hz"]), glow_full_hz=float(e["glow_full_hz"]),
            citation=e["citation"], suppressible=_suppressible(bid, e),
        )
        reason = _problem([i for r in readout for i in r["root_ids"]], index_of)
        if empty:
            reason = f"readout item(s) with no root IDs: {', '.join(empty)}"
        if reason:
            log.warning("behavior %s disabled: %s", bid, reason)
            disabled[bid] = reason
        else:
            behaviors[bid] = b

    return Config(channels=channels, behaviors=behaviors, disabled=disabled,
                  keyword_guards=_word_lists("keyword_guards", raw.get("keyword_guards")))
