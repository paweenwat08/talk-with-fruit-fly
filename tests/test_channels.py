from pathlib import Path

import pandas as pd
import pytest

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


@pytest.mark.skipif(not REAL_INDEX.exists(), reason="neuron index not built")
def test_real_config_loads():
    ids = pd.read_parquet(REAL_INDEX, columns=["root_id"]).root_id
    index_of = {int(r): i for i, r in enumerate(ids)}
    config = load_config(REAL_CONFIG, index_of)
    print("disabled:", config.disabled)
    for cid in ("sugar", "bitter"):
        assert cid in config.channels
    assert "feeding" in config.behaviors
