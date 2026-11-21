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
