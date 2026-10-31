from pathlib import Path

import pandas as pd
import pytest
import yaml

from flybrain.channels import load_config

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "channels_tiny.yaml"
REAL_CONFIG = ROOT / "config" / "channels.yaml"
REAL_INDEX = ROOT / "data" / "processed" / "neuron_index.parquet"

INDEX_OF = {1: 0, 2: 1}


@pytest.fixture
def config():
    return load_config(FIXTURE, INDEX_OF)


def test_loads_valid_channel(config):
    ch = config.channels["good"]
    assert ch.root_ids == [1, 2]
    assert ch.rates_hz == {"low": 50.0, "med": 100.0, "high": 200.0}
    assert ch.note is None
    assert config.behaviors["act"].readout == [{"name": "N1", "root_ids": [1]}]


def test_missing_id_disables(config):
    assert "missing" not in config.channels
    assert "999" in config.disabled["missing"]


def test_empty_ids_disable(config):
    assert "empty" not in config.channels
    assert "empty" in config.disabled


def test_bad_yaml_raises(tmp_path):
    text = FIXTURE.read_text().replace(
        "    rates_hz: {low: 50, med: 100, high: 200}\n", "", 1
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text(text)
    with pytest.raises(ValueError, match="good"):
        load_config(bad, INDEX_OF)


def test_run_caps_default_none(config):
    ch = config.channels["good"]
    assert ch.max_trials is None and ch.max_sim_ms is None


def _with_caps(tmp_path, caps: str):
    text = FIXTURE.read_text().replace(
        "    rates_hz: {low: 50, med: 100, high: 200}\n",
        "    rates_hz: {low: 50, med: 100, high: 200}\n" + caps, 1
    )
    path = tmp_path / "caps.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_run_caps_parsed(tmp_path):
    path = _with_caps(tmp_path, "    max_trials: 2\n    max_sim_ms: 500\n")
    ch = load_config(path, INDEX_OF).channels["good"]
    assert ch.max_trials == 2 and isinstance(ch.max_trials, int)
    assert ch.max_sim_ms == 500.0 and isinstance(ch.max_sim_ms, float)


@pytest.mark.parametrize("caps", [
    "    max_trials: 0\n", "    max_trials: -1\n", "    max_trials: 2.5\n",
    "    max_trials: two\n", "    max_sim_ms: 0\n", "    max_sim_ms: -5\n",
    "    max_sim_ms: fast\n", "    max_trials: true\n",
])
def test_run_caps_invalid_raise(tmp_path, caps):
    with pytest.raises(ValueError, match="good"):
        load_config(_with_caps(tmp_path, caps), INDEX_OF)


def test_chip_intensity_default_med(config):
    assert config.channels["good"].chip_intensity == "med"


def test_chip_intensity_parsed(tmp_path):
    path = _with_caps(tmp_path, "    chip_intensity: high\n")
    assert load_config(path, INDEX_OF).channels["good"].chip_intensity == "high"


@pytest.mark.parametrize("value", ["max", "HIGH", "1", "true"])
def test_chip_intensity_invalid_raise(tmp_path, value):
    with pytest.raises(ValueError, match="good"):
        load_config(_with_caps(tmp_path, f"    chip_intensity: {value}\n"), INDEX_OF)


def test_min_intensity_default_none(config):
    assert config.channels["good"].min_intensity is None


def test_min_intensity_parsed(tmp_path):
    path = _with_caps(tmp_path, "    min_intensity: high\n")
    assert load_config(path, INDEX_OF).channels["good"].min_intensity == "high"


@pytest.mark.parametrize("value", ["max", "HIGH", "1", "true"])
def test_min_intensity_invalid_raise(tmp_path, value):
    with pytest.raises(ValueError, match="good"):
        load_config(_with_caps(tmp_path, f"    min_intensity: {value}\n"), INDEX_OF)


def _with_behavior(tmp_path, old, new):
    text = FIXTURE.read_text().replace(old, new, 1)
    path = tmp_path / "beh.yaml"
    path.write_text(text)
    return path


def test_suppressible_default_false_and_parsed(config, tmp_path):
    assert config.behaviors["act"].suppressible is False
    path = _with_behavior(tmp_path, "    threshold_hz: 5\n", "    threshold_hz: 5\n    suppressible: true\n")
    assert load_config(path, INDEX_OF).behaviors["act"].suppressible is True


@pytest.mark.parametrize("value", ["yes please", "1", "0"])
def test_suppressible_non_bool_raises(tmp_path, value):
    path = _with_behavior(tmp_path, "    threshold_hz: 5\n", f"    threshold_hz: 5\n    suppressible: {value}\n")
    with pytest.raises(ValueError, match="act"):
        load_config(path, INDEX_OF)


def test_empty_readout_root_ids_disables_behavior(tmp_path):
    path = _with_behavior(tmp_path, "      - {name: N1, root_ids: [1]}\n",
                          "      - {name: N1, root_ids: [1]}\n      - {name: N2, root_ids: []}\n")
    config = load_config(path, INDEX_OF)
    assert "act" not in config.behaviors
    assert "N2" in config.disabled["act"]


@pytest.mark.skipif(not REAL_INDEX.exists(), reason="neuron index not built")
def test_real_config_loads():
    ids = pd.read_parquet(REAL_INDEX, columns=["root_id"]).root_id
    index_of = {int(r): i for i, r in enumerate(ids)}
    config = load_config(REAL_CONFIG, index_of)
    print("disabled:", config.disabled)
    for cid in ("sugar", "bitter", "hearing"):
        assert cid in config.channels
    assert "feeding" in config.behaviors
    if "antenna_touch" in config.channels:
        assert config.channels["antenna_touch"].chip_intensity == "high"
    assert config.behaviors["feeding"].suppressible is True
    if "antenna_touch" in config.channels:
        assert config.channels["antenna_touch"].min_intensity == "high"


def test_keywords_default_empty(config):
    assert config.channels["good"].keywords == {}


def test_keywords_parsed(tmp_path):
    path = _with_caps(tmp_path, "    keywords: {en: [good, fine], th: [ดี]}\n")
    assert load_config(path, INDEX_OF).channels["good"].keywords == {"en": ["good", "fine"], "th": ["ดี"]}


@pytest.mark.parametrize("kw", [
    "    keywords: [good]\n", "    keywords: {en: good}\n", "    keywords: {en: [1, 2]}\n",
    "    keywords: {fr: [bon]}\n",
])
def test_keywords_invalid_raise(tmp_path, kw):
    with pytest.raises(ValueError, match="good"):
        load_config(_with_caps(tmp_path, kw), INDEX_OF)


def test_real_config_has_keywords():
    raw = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    for cid, e in raw["channels"].items():
        assert e["keywords"]["en"] and e["keywords"]["th"], cid


def test_keyword_guards_default_empty(config):
    assert config.keyword_guards == {}


def test_keyword_guards_parsed_and_validated(tmp_path):
    text = FIXTURE.read_text() + "keyword_guards: {th: [น้ำใจ]}\n"
    path = tmp_path / "g.yaml"
    path.write_text(text, encoding="utf-8")
    assert load_config(path, INDEX_OF).keyword_guards == {"th": ["น้ำใจ"]}
    path.write_text(FIXTURE.read_text() + "keyword_guards: {th: น้ำใจ}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="keyword_guards"):
        load_config(path, INDEX_OF)
