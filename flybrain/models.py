from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class Weights:
    matrix: csr_matrix  # [N, N], row = pre, col = post, signed synapse count (float32)
    root_ids: np.ndarray  # int64, length N
    cell_types: list  # str | None, length N
    index_of: dict  # root_id -> row/col index


@dataclass
class Channel:
    id: str
    label: str
    emoji: str
    example: str
    meaning: str
    root_ids: list  # list[int]
    rates_hz: dict  # {"low"|"med"|"high": float}
    citation: str
    note: str | None = None


@dataclass
class Behavior:
    id: str
    label: str
    region: str  # proboscis | antennae | wings
    readout: list  # [{"name": str, "root_ids": list[int]}]
    threshold_hz: float
    glow_full_hz: float
    citation: str


@dataclass
class Config:
    channels: dict  # id -> Channel
    behaviors: dict  # id -> Behavior
    disabled: dict  # id -> reason
