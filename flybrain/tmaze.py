"""Simulated T-maze: MBON drive per fly and the preference index."""
import numpy as np


def drive(trial_hz: np.ndarray, mcfg) -> np.ndarray:
    """Per trial: mean rate of approach MBONs (sign +1) minus mean rate of avoid MBONs (sign -1).

    Group-normalised (not a signed sum) because approach rows outnumber avoid rows,
    so a signed sum would bias every odor, and air, toward approach. A group with
    no rows contributes 0; unknown-sign MBONs never contribute.
    """
    trial_hz = np.asarray(trial_hz, dtype=np.float64)
    sign = np.asarray(mcfg.mbon_sign)
    rows = np.asarray(mcfg.mbon_rows)
    out = np.zeros(trial_hz.shape[1], dtype=np.float64)
    for s in (1, -1):
        group = rows[sign == s]
        if group.size:
            out += s * trial_hz[group].mean(axis=0)
    return out


def expected_pi(drive_a, drive_b, beta: float) -> float:
    """Deterministic PI: mean over flies of 2*sigmoid(beta*(a-b)) - 1 (spec §14.5).

    Computed as tanh(x/2), the same function, which is exactly 0 for equal drives
    and saturates at +-1 without overflow.
    """
    drive_a, drive_b = np.asarray(drive_a, dtype=np.float64), np.asarray(drive_b, dtype=np.float64)
    if drive_a.shape != drive_b.shape or drive_a.ndim != 1 or drive_a.size == 0:
        raise ValueError("drive_a and drive_b must be equal-length, non-empty 1-D arrays")
    return float(np.mean(np.tanh(0.5 * beta * (drive_a - drive_b))))


def preference(drive_a, drive_b, beta: float, seed: int) -> dict:
    """Fly i (paired by trial index) picks arm A with prob sigmoid(beta * (drive_a[i] - drive_b[i]))."""
    drive_a, drive_b = np.asarray(drive_a, dtype=np.float64), np.asarray(drive_b, dtype=np.float64)
    if drive_a.shape != drive_b.shape or drive_a.ndim != 1 or drive_a.size == 0:
        raise ValueError("drive_a and drive_b must be equal-length, non-empty 1-D arrays")
    x = np.clip(beta * (drive_a - drive_b), -500.0, 500.0)
    p_a = 1.0 / (1.0 + np.exp(-x))
    picks_a = np.random.default_rng(seed).random(drive_a.size) < p_a
    n = int(drive_a.size)
    n_a = int(picks_a.sum())
    n_b = n - n_a
    p = n_a / n
    return {
        "pi": (n_a - n_b) / n,
        "se": float(2.0 * np.sqrt(p * (1.0 - p) / n)),
        "n_a": n_a,
        "n_b": n_b,
        "choices": ["a" if c else "b" for c in picks_a],
    }
