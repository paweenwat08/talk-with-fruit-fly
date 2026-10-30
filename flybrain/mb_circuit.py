"""The memory centre (mushroom body) of the connectome, with the antennal lobe bypassed (spec §14).

Kept neurons, selected by `cell_types` regexes in config/memory.yaml:
  * every projection neuron (`pn` pattern) with at least one synapse onto a KC,
  * all KCs, MBONs, APL, DPM, PAM and PPL1.
Every synapse among kept neurons is copied exactly (signed counts, explicit zeros
included); none is added and all others are dropped. The ORN/HRN/TRN receptor
neurons are not kept: `load_memory_config` builds the glomerulus pool from the
full neuron index's cell types (its `receptor_types` argument) instead.
"""
import re
from pathlib import Path

import numpy as np
import yaml

from flybrain.models import Weights

GROUPS = ("kc", "mbon", "apl", "dpm", "pam", "ppl1")


def _match(types: list, pattern: str) -> np.ndarray:
    rx = re.compile(pattern)
    return np.array([i for i, t in enumerate(types) if t and rx.search(t)], dtype=np.int64)


def build_mb_circuit(weights: Weights, mcfg_path: Path) -> Weights:
    with open(mcfg_path, encoding="utf-8") as f:
        patterns = yaml.safe_load(f)["cell_types"]
    types = weights.cell_types
    m = weights.matrix.tocsr()
    rows = {g: _match(types, patterns[g]) for g in GROUPS + ("pn",)}
    for g, r in rows.items():
        if r.size == 0:
            raise ValueError(f"memory config 'cell_types.{g}' matches no neurons")
    kc = rows["kc"]
    pn = rows["pn"]
    # >= 1 synapse onto a KC: non-zero signed count (as in Probe 3)
    pn_to_kc = pn[np.asarray(abs(m[pn][:, kc]).sum(axis=1)).ravel() > 0]
    keep = np.unique(np.concatenate([pn_to_kc] + [rows[g] for g in GROUPS]))
    sub = m[keep][:, keep].tocsr().astype(np.float32)
    sub.sum_duplicates()
    sub.sort_indices()
    root_ids = np.asarray(weights.root_ids, dtype=np.int64)[keep]
    return Weights(
        matrix=sub,
        root_ids=root_ids,
        cell_types=[types[i] for i in keep],
        index_of={int(r): i for i, r in enumerate(root_ids)},
    )
