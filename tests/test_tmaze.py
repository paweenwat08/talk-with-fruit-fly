import numpy as np
import pytest

from flybrain.tmaze import drive, expected_pi, preference
from test_plasticity import toy  # MBON row 2 sign +1, row 3 sign -1


def test_equal_drives_near_zero():
    d = np.full(10, 3.0)
    pis = [preference(d, d, beta=1.0, seed=s)["pi"] for s in range(200)]
    assert abs(np.mean(pis)) < 0.05


def test_sign_follows_table():
    _, mc = toy()
    trial_hz = np.zeros((5, 4), dtype=np.float32)
    trial_hz[2, :2] = 20.0  # approach MBON active in trials 0,1
    trial_hz[3, 2:] = 20.0  # avoid MBON active in trials 2,3
    assert np.allclose(drive(trial_hz, mc), [20, 20, -20, -20])
    hi, lo = np.full(10, 20.0), np.zeros(10)
    assert preference(hi, lo, beta=5.0, seed=0)["pi"] == 1.0
    assert preference(lo, hi, beta=5.0, seed=0)["pi"] == -1.0


def test_drive_signed_sum():
    """Spec §15.2: V = sum_m s_m * r_m, not normalised per group."""
    _, mc = toy()
    mc.mbon_rows = np.array([1, 2, 3])
    mc.mbon_sign = np.array([1, 1, -1], dtype=np.int8)
    trial_hz = np.array([[0, 1], [10, 2], [30, 4], [5, 8]], dtype=np.float32)
    assert np.allclose(drive(trial_hz, mc), [10 + 30 - 5, 2 + 4 - 8])
    mc.mbon_sign = np.array([1, 0, -1], dtype=np.int8)  # sign 0 contributes nothing
    assert np.allclose(drive(trial_hz, mc), [10 - 5, 2 - 8])


def test_seeded_deterministic():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=10), rng.normal(size=10)
    r1, r2 = preference(a, b, 1.0, 7), preference(a, b, 1.0, 7)
    assert r1 == r2
    assert r1["n_a"] + r1["n_b"] == 10
    assert set(r1["choices"]) <= {"a", "b"} and len(r1["choices"]) == 10
    p = r1["n_a"] / 10
    assert r1["pi"] == pytest.approx((r1["n_a"] - r1["n_b"]) / 10)
    assert r1["se"] == pytest.approx(2 * np.sqrt(p * (1 - p) / 10))


def test_preference_length_mismatch():
    with pytest.raises(ValueError):
        preference(np.zeros(3), np.zeros(4), 1.0, 0)


def test_expected_pi():
    d = np.array([1.0, 2.0, 30.0])
    assert expected_pi(d, d, beta=0.7) == 0.0  # exactly 0 for equal drives
    a, b = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    want = np.mean(2.0 / (1.0 + np.exp(-0.5 * np.array([2.0, -1.0]))) - 1.0)
    assert expected_pi(a, b, 0.5) == pytest.approx(want)
    assert expected_pi(a + 5, b, 0.5) > 0 and expected_pi(b, a + 5, 0.5) < 0
    assert expected_pi(np.array([1e6]), np.array([0.0]), 1.0) == 1.0  # no overflow
    assert isinstance(expected_pi(a, b, 0.5), float)
    with pytest.raises(ValueError):
        expected_pi(np.zeros(2), np.zeros(3), 1.0)
