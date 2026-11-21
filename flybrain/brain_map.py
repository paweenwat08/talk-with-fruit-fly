"""The live brain map (design docs/superpowers/specs/2026-11-21-brain-map-design.md).

activity(): the neurons a chat simulation drove above rest, with their spikes per 50 ms bin, in a
compact form sent with each chat reply. Only simulation data: nothing here is decorative.
"""
import base64
import struct
from pathlib import Path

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


# ----- neuron positions (front view) -------------------------------------------------------------
# Built from the FlyWire annotation table (Schlegel et al. 2024; data/raw/flywire_annotations/),
# which is read as data only. Layout, little-endian: b"FLYMAP1\0", uint32 n, uint32 placed,
# n x (uint16 x, uint16 y), n x uint8 class. Order = the model's neuron index.

MAGIC = b"FLYMAP1\0"
CLASSES = ("other", "sensory", "optic", "central", "visual_projection", "ascending", "descending", "motor")
HIDDEN = 255


def build_positions(tsv: Path, index_parquet: Path, out: Path) -> int:
    """Write the positions file; returns how many neurons got a position."""
    import pandas as pd

    from flybrain.vault import _atomic

    ann = pd.read_csv(tsv, sep="\t", usecols=["root_id", "pos_x", "pos_y", "super_class"],
                      dtype={"root_id": "int64"}).drop_duplicates("root_id")
    order = pd.read_parquet(index_parquet, columns=["root_id"])
    m = order.merge(ann, on="root_id", how="left")
    placed = m["pos_x"].notna() & m["pos_y"].notna()
    x, y = m["pos_x"].to_numpy(float), m["pos_y"].to_numpy(float)
    n = len(m)
    xy = np.zeros((n, 2), dtype="<u2")
    if placed.any():
        p = placed.to_numpy()
        x0, y0 = x[p].min(), y[p].min()
        span = max(x[p].max() - x0, y[p].max() - y0) or 1.0
        scale = 65535.0 / span  # one scale for both axes keeps the brain's shape
        xy[p, 0] = np.floor((x[p] - x0) * scale)
        xy[p, 1] = np.floor((y[p] - y0) * scale)
    lookup = {c: i for i, c in enumerate(CLASSES)}
    cls = np.array([lookup.get(c, 0) if ok else HIDDEN for c, ok in zip(m["super_class"], placed)], dtype=np.uint8)
    body = MAGIC + struct.pack("<II", n, int(placed.sum())) + xy.tobytes() + cls.tobytes()
    _atomic(Path(out), lambda f: f.write(body))
    return int(placed.sum())


def _count_in(path: Path):
    try:
        with open(path, "rb") as f:
            head = f.read(16)
    except OSError:
        return None
    return struct.unpack("<I", head[8:12])[0] if head[:8] == MAGIC and len(head) == 16 else None


def ensure_positions(tsv: Path, index_parquet: Path, out: Path, n_neurons: int | None = None) -> Path:
    """The positions file, (re)built when missing or made for another neuron count.
    FileNotFoundError when it has to be built and the annotation table isn't there."""
    have = _count_in(Path(out))
    if have is not None:
        if n_neurons is None:
            import pyarrow.parquet as pq
            n_neurons = pq.ParquetFile(index_parquet).metadata.num_rows
        if have == n_neurons:
            return Path(out)
    if not Path(tsv).exists():
        raise FileNotFoundError(str(tsv))
    build_positions(tsv, index_parquet, out)
    return Path(out)
