from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class Weights:
    matrix: csr_matrix  # [N, N], row = pre, col = post, signed synapse count (float32)
    root_ids: np.ndarray  # int64, length N
    cell_types: list  # str | None, length N
    index_of: dict  # root_id -> row/col index
