"""KC -> MBON learning rules. Pure functions over per-synapse factor arrays."""
import numpy as np


def kc_active(mean_hz: np.ndarray, mcfg) -> np.ndarray:
    """One bool per KC->MBON synapse: presynaptic KC at or above threshold."""
    return np.asarray(mean_hz)[mcfg.syn_pre] >= mcfg.params["kc_threshold_hz"]


def compartment_dopamine(mean_hz: np.ndarray, mcfg) -> np.ndarray:
    """Per synapse: clip(weighted mean DAN rate onto the post MBON / dan_ref_hz, 0, 1)."""
    mean_hz = np.asarray(mean_hz)
    ref = mcfg.params["dan_ref_hz"]
    d_row = {}
    for j, (dans, w) in mcfg.mbon_dans.items():
        w = np.asarray(w, dtype=np.float64)
        d_row[j] = float(np.clip((w * mean_hz[dans]).sum() / w.sum() / ref, 0.0, 1.0))
    return np.array([d_row.get(int(j), 0.0) for j in mcfg.syn_post], dtype=np.float64)


def learn(factors: np.ndarray, mean_hz: np.ndarray, mcfg) -> np.ndarray:
    """Pairing: f <- max(floor, f * (1 - eta * a * d)). Returns a new array."""
    p = mcfg.params
    a = kc_active(mean_hz, mcfg)
    d = compartment_dopamine(mean_hz, mcfg)
    out = np.asarray(factors, dtype=np.float64) * (1.0 - p["eta"] * a * d)
    return np.maximum(p["floor"], out)


def extinguish(factors: np.ndarray, mean_hz: np.ndarray, mcfg) -> np.ndarray:
    """Extinction: f <- f + eps * a * (1 - f), capped at 1. Returns a new array."""
    f = np.asarray(factors, dtype=np.float64)
    a = kc_active(mean_hz, mcfg)
    return np.minimum(1.0, f + mcfg.params["epsilon"] * a * (1.0 - f))
