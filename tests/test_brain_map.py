import base64

import numpy as np

from flybrain import brain_map
from flybrain.models import FiringRates


def _rates(mean, bins):
    mean = np.asarray(mean, float)
    return FiringRates(mean, np.zeros_like(mean), None, np.asarray(bins, np.uint16))


def _decode(act):
    idx = np.frombuffer(base64.b64decode(act["neurons"]), "<u4")
    counts = np.frombuffer(base64.b64decode(act["counts"]), np.uint8).reshape(len(idx), act["n_bins"])
    inputs = np.frombuffer(base64.b64decode(act["inputs"]), "<u4")
    return idx, counts, inputs


BASE = _rates([1.0, 1.0, 1.0, 1.0], np.zeros((4, 2)))


def test_constants():
    assert brain_map.MIN_RISE_HZ == 5.0 and brain_map.MAX_ACTIVE == 5000


def test_activity_picks_rises_above_5hz_sorted_by_rise():
    r = _rates([1.0, 7.0, 30.0, 5.9], [[0, 0], [3, 4], [10, 20], [1, 1]])
    act = brain_map.activity(r, BASE, [2, 0], sim_ms=100.0, trials=2)
    idx, counts, inputs = _decode(act)
    assert list(idx) == [2, 1]            # 3 rose 4.9 Hz: below 5
    assert counts.tolist() == [[10, 20], [3, 4]]
    assert list(inputs) == [0, 2]
    assert (act["bin_ms"], act["sim_ms"], act["trials"], act["n_bins"], act["n_active"]) == (50.0, 100.0, 2, 2, 2)


def test_top_5000_only(monkeypatch):
    monkeypatch.setattr(brain_map, "MAX_ACTIVE", 2)
    r = _rates([10.0, 30.0, 20.0, 40.0], np.ones((4, 2)))
    idx, _, _ = _decode(brain_map.activity(r, BASE, [], sim_ms=100.0, trials=1))
    assert list(idx) == [3, 1]


def test_counts_capped_at_255():
    r = _rates([100.0, 1.0, 1.0, 1.0], [[400, 255], [0, 0], [0, 0], [0, 0]])
    _, counts, _ = _decode(brain_map.activity(r, BASE, [], sim_ms=100.0, trials=1))
    assert counts.tolist() == [[255, 255]]


def test_empty_activity_when_nothing_rises():
    act = brain_map.activity(BASE, BASE, [1], sim_ms=100.0, trials=1)
    idx, counts, inputs = _decode(act)
    assert act["n_active"] == 0 and len(idx) == 0 and counts.shape == (0, 2) and list(inputs) == [1]


def test_none_without_bins():
    r = FiringRates(np.ones(4), np.zeros(4))
    assert brain_map.activity(r, BASE, [], sim_ms=100.0, trials=1) is None


# -- positions file ------------------------------------------------------------------------

import struct

import pandas as pd
import pytest

ROOTS = [11, 12, 13, 14, 15, 16]


def _write_inputs(tmp_path, n_index=6):
    tsv = tmp_path / "ann.tsv"
    rows = [  # root_id, pos_x, pos_y, super_class
        (11, 1000.0, 500.0, "sensory"), (12, 3000.0, 500.0, "optic"), (13, 2000.0, 1500.0, "central"),
        (14, 1000.0, 1500.0, "motor"), (15, 2500.0, 1000.0, "weird_new_class"),
    ]  # 16 has no row: hidden
    pd.DataFrame(rows, columns=["root_id", "pos_x", "pos_y", "super_class"]).assign(pos_z=1.0, side="left") \
        .to_csv(tsv, sep="\t", index=False)
    idx = tmp_path / "index.parquet"
    pd.DataFrame({"root_id": ROOTS[:n_index], "primary_type": ["x"] * n_index}).to_parquet(idx)
    return tsv, idx


def _read(path):
    b = path.read_bytes()
    assert b[:8] == b"FLYMAP1\0"
    n, placed = struct.unpack("<II", b[8:16])
    xy = np.frombuffer(b[16:16 + 4 * n], "<u2").reshape(n, 2)
    cls = np.frombuffer(b[16 + 4 * n:16 + 5 * n], np.uint8)
    return n, placed, xy, cls


def test_build_layout_and_hidden_neuron(tmp_path):
    tsv, idx = _write_inputs(tmp_path)
    out = tmp_path / "brain_map.bin"
    assert brain_map.build_positions(tsv, idx, out) == 5
    n, placed, xy, cls = _read(out)
    assert (n, placed) == (6, 5) and cls[5] == brain_map.HIDDEN
    assert xy[0].tolist() == [0, 0]                    # min x, min y
    assert xy[1, 0] == 65535                           # widest axis spans the full range
    assert xy[3, 1] == 65535 // 2                      # y keeps the aspect (x range 2000, y range 1000)


def test_class_bytes(tmp_path):
    tsv, idx = _write_inputs(tmp_path)
    out = tmp_path / "brain_map.bin"
    brain_map.build_positions(tsv, idx, out)
    cls = _read(out)[3]
    c = brain_map.CLASSES
    assert cls[:5].tolist() == [c.index("sensory"), c.index("optic"), c.index("central"), c.index("motor"), 0]


def test_ensure_rebuilds_on_count_mismatch(tmp_path):
    tsv, idx = _write_inputs(tmp_path, n_index=4)
    out = tmp_path / "brain_map.bin"
    brain_map.build_positions(tsv, idx, out)
    assert _read(out)[0] == 4
    _, idx6 = _write_inputs(tmp_path, n_index=6)
    brain_map.ensure_positions(tsv, idx6, out, n_neurons=6)
    assert _read(out)[0] == 6


def test_ensure_keeps_matching_file(tmp_path):
    tsv, idx = _write_inputs(tmp_path)
    out = tmp_path / "brain_map.bin"
    brain_map.build_positions(tsv, idx, out)
    before = out.stat().st_mtime_ns
    tsv.unlink()  # not needed when the file already matches
    assert brain_map.ensure_positions(tsv, idx, out, n_neurons=6) == out
    assert out.stat().st_mtime_ns == before


def test_ensure_missing_tsv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        brain_map.ensure_positions(tmp_path / "no.tsv", tmp_path / "no.parquet", tmp_path / "o.bin", n_neurons=6)
