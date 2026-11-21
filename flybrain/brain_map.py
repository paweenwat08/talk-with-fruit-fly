"""The live brain map (design docs/superpowers/specs/2026-11-21-brain-map-design.md).

activity(): the neurons a chat simulation drove above rest, with their spikes per 50 ms bin, in a
compact form sent with each chat reply. Only simulation data: nothing here is decorative.
"""
import base64

import numpy as np

from flybrain.brain import BIN_MS

MIN_RISE_HZ = 5.0
MAX_ACTIVE = 5000


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def activity(rates, baseline, input_rows, sim_ms: float, trials: int) -> dict | None:
    """Neurons whose mean rate rose >= MIN_RISE_HZ over `baseline`, biggest rise first (at most
    MAX_ACTIVE), with spike counts per bin (all trials, capped at 255). None without bins."""
    bins = getattr(rates, "bin_counts", None)
    if bins is None:
        return None
    rise = np.asarray(rates.mean_hz, float) - np.asarray(baseline.mean_hz, float)
    cand = np.flatnonzero(rise >= MIN_RISE_HZ)
    idx = cand[np.argsort(-rise[cand], kind="stable")][:MAX_ACTIVE]
    counts = np.minimum(bins[idx], 255).astype(np.uint8)
    return {
        "bin_ms": BIN_MS,
        "sim_ms": float(sim_ms),
        "trials": int(trials),
        "n_bins": int(bins.shape[1]),
        "n_active": int(len(idx)),
        "neurons": _b64(idx.astype("<u4")),
        "counts": _b64(counts),
        "inputs": _b64(np.array(sorted(int(r) for r in input_rows), dtype="<u4")),
    }
