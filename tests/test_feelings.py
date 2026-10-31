from pathlib import Path

import pytest

from conftest import with_feelings
from flybrain import feelings
from flybrain.models import Channel, Config, StimulusPlan

FEELINGS_YAML = Path(__file__).resolve().parents[1] / "config" / "feelings.yaml"
ALL_CHANNELS = ("sugar", "water", "bitter", "antenna_touch", "looming", "hearing")


def _ch(cid):
    return Channel(id=cid, label=cid, emoji="x", example="e", meaning="m", root_ids=[1],
                   rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c")


@pytest.fixture
def config():
    return with_feelings(Config(channels={c: _ch(c) for c in ALL_CHANNELS}, behaviors={}, disabled={}))


@pytest.mark.parametrize("percent,level", [(0, None), (14, None), (15, "low"), (39, "low"), (40, "med"),
                                           (69, "med"), (70, "high"), (100, "high")])
def test_level_boundaries(percent, level):
    assert feelings.level(percent) == level


def test_clean_drops_unknown_and_merges(config):
    items = [{"id": "fear", "percent": 40}, {"id": "fear", "percent": 72}, {"id": "lonely", "percent": 90}]
    assert feelings.clean(items, config) == [("fear", 72)]


def test_clean_clamps_and_rounds(config):
    items = [{"id": "fear", "percent": 150}, {"id": "bad", "percent": -5}, {"id": "sweet", "percent": 72.6}]
    assert feelings.clean(items, config) == [("fear", 100), ("sweet", 73)]  # -5 clamps to 0: not a feeling


def test_clean_rejects_non_numbers(config):
    items = [{"id": "fear", "percent": "72"}, {"id": "bad", "percent": True}, {"id": "sweet"},
             "not a dict", {"id": 3, "percent": 50}]
    assert feelings.clean(items, config) == []


def test_clean_sorts_by_percent_descending(config):
    items = [{"id": "touch", "percent": 20}, {"id": "bad", "percent": 85}, {"id": "fear", "percent": 72}]
    assert feelings.clean(items, config) == [("bad", 85), ("fear", 72), ("touch", 20)]


def test_to_channels(config):
    felt = [("bad", 85), ("fear", 72), ("disgust", 40), ("sweet", 10)]
    assert feelings.to_channels(felt, config) == [("bitter", "med"), ("looming", "high")]  # capped bad < disgust


def test_to_channels_stronger_feeling_wins_a_shared_channel(config):
    config.feelings["dread"] = feelings.Feeling("dread", "Dread", "m", "looming")
    assert feelings.to_channels([("dread", 20), ("fear", 72)], config) == [("looming", "high")]


def test_for_channel(config):
    assert feelings.for_channel(config, "looming") == "fear"
    assert feelings.for_channel(config, "nothing") is None


def test_load_real_file():
    loaded = feelings.load_feelings(FEELINGS_YAML, ALL_CHANNELS)
    assert {f.id: f.channel for f in loaded.values()} == {
        "sweet": "sugar", "thirst": "water", "disgust": "bitter", "fear": "looming", "touch": "antenna_touch",
        "voice": "hearing", "good": "sugar", "bad": "bitter", "hunger": None}
    assert {f.id for f in loaded.values() if f.max_level} == {"good", "bad"}
    assert loaded["good"].max_level == "low" and loaded["bad"].max_level == "low"
    assert loaded["sweet"].label == "Sweet craving"
    assert loaded["hunger"].meaning == "being hungry or starving"


def test_load_unknown_channel_fails(tmp_path):
    bad = tmp_path / "f.yaml"
    bad.write_text("feelings:\n  - {id: smelly, label: Smelly, meaning: m, channel: smell}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="smell"):
        feelings.load_feelings(bad, ALL_CHANNELS)


def test_load_bad_max_level_fails(tmp_path):
    bad = tmp_path / "f.yaml"
    bad.write_text("feelings:\n  - {id: good, label: Good, meaning: m, channel: sugar, max_level: huge}\n",
                   encoding="utf-8")
    with pytest.raises(ValueError, match="good"):
        feelings.load_feelings(bad, ALL_CHANNELS)


def test_to_channels_caps_at_max_level(config):
    assert feelings.to_channels([("good", 100), ("bad", 50)], config) == [("sugar", "low"), ("bitter", "low")]
    assert feelings.to_channels([("good", 100), ("sweet", 80)], config) == [("sugar", "high")]


def test_load_duplicate_id_fails(tmp_path):
    bad = tmp_path / "f.yaml"
    bad.write_text("feelings:\n  - {id: fear, label: A, meaning: m, channel: looming}\n"
                   "  - {id: fear, label: B, meaning: m, channel: null}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fear"):
        feelings.load_feelings(bad, ALL_CHANNELS)


def test_describe_sends_actual_level(config):
    plan = StimulusPlan(channels=[("looming", "high")], unmapped=None,
                        feelings=[("hunger", 85), ("fear", 20), ("sweet", 10)])
    assert feelings.describe(plan, config) == [
        {"id": "hunger", "label": "Hunger", "percent": 85, "sends": None},
        {"id": "fear", "label": "Fear", "percent": 20, "sends": "looming · high"},
        {"id": "sweet", "label": "Sweet craving", "percent": 10, "sends": "not sent (under 15%)"},
    ]


def test_clean_drops_zero_percent(config):
    items = [{"id": "sweet", "percent": 0}, {"id": "good", "percent": 0.4}, {"id": "fear", "percent": 1}]
    assert feelings.clean(items, config) == [("fear", 1)]


@pytest.mark.parametrize("fid,percent,expected", [
    ("good", 85, {"signal": "reward", "pairings": 6}),
    ("bad", 40, {"signal": "punishment", "pairings": 4}),
    ("bad", 15, {"signal": "punishment", "pairings": 2}),
    ("bad", 14, None),
    ("fear", 90, None),
])
def test_teaching(fid, percent, expected):
    assert feelings.teaching(fid, percent) == expected


def test_clean_words_only_good_and_bad(config):
    items = [{"id": "bad", "percent": 85, "word": "Die"}, {"id": "hunger", "percent": 60, "word": "starve"},
             {"id": "good", "percent": 40, "word": ""}, {"id": "fear", "percent": 50, "word": 7}]
    felt = feelings.clean(items, config)
    assert feelings.clean_words(items, felt) == {"bad": "die"}
    long = [{"id": "bad", "percent": 85, "word": "x" * 41}]
    assert feelings.clean_words(long, feelings.clean(long, config)) == {}


def test_describe_adds_teach(config):
    plan = StimulusPlan(channels=[], unmapped=None, feelings=[("fear", 90), ("bad", 85), ("good", 10)],
                        feeling_words={"bad": "die"})
    out = {d["id"]: d for d in feelings.describe(plan, config)}
    assert out["bad"]["teach"] == {"word": "die", "signal": "punishment", "pairings": 6}
    assert "teach" not in out["good"] and "teach" not in out["fear"]


def test_clean_drops_nan_and_infinity(config):
    items = [{"id": "fear", "percent": float("nan")}, {"id": "bad", "percent": float("inf")},
             {"id": "sweet", "percent": 60}]
    assert feelings.clean(items, config) == [("sweet", 60)]


def test_clean_words_strips_punctuation_and_rejects_phrases(config):
    items = [{"id": "bad", "percent": 85, "word": "Die!"}, {"id": "good", "percent": 60, "word": "your friends"}]
    assert feelings.clean_words(items, feelings.clean(items, config)) == {"bad": "die"}
    only_marks = [{"id": "bad", "percent": 85, "word": "?!"}]
    assert feelings.clean_words(only_marks, feelings.clean(only_marks, config)) == {}
