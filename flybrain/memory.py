"""Per-word memory: multiplicative factors on KC->MBON synapses."""
from dataclasses import dataclass

import numpy as np

from flybrain.models import Weights


@dataclass
class WordMemory:
    word: str
    factors: np.ndarray  # aligned with mcfg.syn_pos, length S, initial ones
    scale: float = 1.0


def combined_factor(memories: list, floor: float) -> np.ndarray:
    """exp(sum scale * log f), clipped to [floor, 1]. Order independent."""
    if not memories:
        raise ValueError("combined_factor needs at least one memory")
    total = np.zeros(len(memories[0].factors), dtype=np.float64)
    for m in memories:
        total += m.scale * np.log(np.maximum(np.asarray(m.factors, dtype=np.float64), 1e-12))
    return np.clip(np.exp(total), floor, 1.0)


def effective_weights(base: Weights, memories: list, mcfg) -> Weights:
    """New Weights with KC->MBON data scaled by the combined factor; base is untouched."""
    if not memories:
        return base
    m = base.matrix.copy()
    m.data[mcfg.syn_pos] = (
        m.data[mcfg.syn_pos] * combined_factor(memories, mcfg.params["floor"])
    ).astype(m.data.dtype)
    return Weights(m, base.root_ids, base.cell_types, base.index_of)
