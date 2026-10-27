from flybrain.models import Channel, Config, StimulusPlan
from flybrain.stimulus import apply_floors


def _ch(cid, floor=None):
    return Channel(id=cid, label=cid, emoji="", example="", meaning="", root_ids=[1],
                   rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c",
                   min_intensity=floor)


CONFIG = Config(channels={"a": _ch("a", "high"), "b": _ch("b", "med"), "c": _ch("c")},
                behaviors={}, disabled={})


def test_raises_to_floor_only():
    plan = StimulusPlan([("a", "low"), ("b", "low"), ("c", "low")], "rest")
    out = apply_floors(plan, CONFIG)
    assert out.channels == [("a", "high"), ("b", "med"), ("c", "low")]
    assert out.unmapped == "rest"


def test_never_lowers():
    plan = StimulusPlan([("a", "high"), ("b", "high")], None)
    assert apply_floors(plan, CONFIG).channels == [("a", "high"), ("b", "high")]


def test_unknown_channel_passes_through():
    plan = StimulusPlan([("zzz", "low")], None)
    assert apply_floors(plan, CONFIG).channels == [("zzz", "low")]
