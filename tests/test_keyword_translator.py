from pathlib import Path

import pytest
import yaml

from flybrain.channels import load_config
from flybrain.translator import NO_CHANNEL
from flybrain.translators import keyword

REAL_CONFIG = Path(__file__).resolve().parents[1] / "config" / "channels.yaml"


@pytest.fixture(scope="module")
def config():
    raw = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    ids = [int(i) for e in raw["channels"].values() for i in e["root_ids"]]
    return load_config(REAL_CONFIG, {i: n for n, i in enumerate(ids)})


def ids(plan):
    return sorted(c for c, _ in plan.channels)


@pytest.mark.parametrize("text,expected", [
    ("here's some sugar water", ["sugar", "water"]),
    ("นี่น้ำตาล", ["sugar"]),
    ("น้ำผึ้งหวาน", ["sugar"]),
    ("a shadow is coming!", ["looming"]),
    ("เป่าหนวด", ["antenna_touch"]),
    ("sugar and a shadow", ["looming", "sugar"]),
    ("Have a sip of plain water", ["water"]),
    ("This tastes bitter and nasty", ["bitter"]),
    ("I'm blowing on your antennae", ["antenna_touch"]),
    ("two coffees", ["bitter"]),
    ("ดื่มน้ำ", ["water"]),
    ("มีเงามา", ["looming"]),
    ("กาแฟขม", ["bitter"]),
    ("Sweet CAKE", ["sugar"]),
    ("อยากกินน้ำ", ["water"]),
    ("พยายามกินยา", ["bitter"]),
    ("I don't like candy but here is water", ["water"]),
])
def test_channels(config, text, expected):
    assert ids(keyword.translate(text, config)) == expected


@pytest.mark.parametrize("text", ["no sugar please", "ไม่มีน้ำตาล", "how do you feel?",
                                  "ไม่ใช่น้ำ", "without any honey", "sugarless thoughts"])
def test_unmapped(config, text):
    plan = keyword.translate(text, config)
    assert plan.channels == []
    assert plan.unmapped == NO_CHANNEL


@pytest.mark.parametrize("text,channel,intensity", [
    ("a little honey", "sugar", "low"),
    ("LOTS of candy!!", "sugar", "high"),
    ("honey", "sugar", "med"),
    ("น้ำนิดหน่อย", "water", "low"),
    ("น้ำตาลเยอะ", "sugar", "high"),
    ("a very big shadow", "looming", "high"),
])
def test_intensity(config, text, channel, intensity):
    assert keyword.translate(text, config).channels == [(channel, intensity)]


def test_cue_applies_to_whole_message(config):
    plan = keyword.translate("a bit of sugar and water", config)
    assert sorted(plan.channels) == [("sugar", "low"), ("water", "low")]


def test_source_label(config):
    assert keyword.translate("sugar", config).source == "keyword translation"
    assert keyword.translate("hello", config).source == "keyword translation"


def test_disabled_channel_never_returned(config):
    from dataclasses import replace
    cfg = replace(config, channels={k: v for k, v in config.channels.items() if k != "looming"})
    assert ids(keyword.translate("a shadow and sugar", cfg)) == ["sugar"]


def test_nfc_normalised(config):
    import unicodedata
    assert ids(keyword.translate(unicodedata.normalize("NFD", "น้ำตาล"), config)) == ["sugar"]
