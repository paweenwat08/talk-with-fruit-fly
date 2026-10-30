import numpy as np
import yaml
from scipy.sparse import csr_matrix

from flybrain.mb_circuit import build_mb_circuit
from flybrain.models import Weights

TYPES = ["ORN_A", "A_adPN", "LN1", "KCab", "MBON01", "APL", "DPM", "PAM01", "PPL101",
         "M_vPNml50", "B_lPN", "DNa01"]
(ORN, PN, LN, KC, MBON, APL, DPM, PAM, PPL1, MPN, PN_NOKC, DN) = range(len(TYPES))
EDGES = [
    (ORN, PN, 9.0),
    (PN, LN, 4.0), (LN, PN, -6.0),  # PN -> LN -> PN loop: LN and both synapses dropped
    (PN, KC, 5.0), (MPN, KC, 2.0),
    (KC, MBON, 3.0), (KC, APL, 7.0), (APL, KC, -8.0), (DPM, KC, 1.0),
    (PAM, MBON, 6.0), (PPL1, MBON, 2.0), (MBON, PAM, -1.0), (KC, KC, 0.0),  # explicit zero
    (PN_NOKC, LN, 3.0), (PN_NOKC, PN, 1.0),  # PN with no KC synapse: dropped
    (MBON, DN, 4.0),
]


def full_brain():
    pre, post, w = zip(*EDGES)
    n = len(TYPES)
    m = csr_matrix((np.array(w, np.float32), (pre, post)), shape=(n, n))
    m.sort_indices()
    ids = np.arange(500, 500 + n, dtype=np.int64)
    return Weights(m, ids, list(TYPES), {int(r): i for i, r in enumerate(ids)})


def cfg(tmp_path):
    p = tmp_path / "memory.yaml"
    p.write_text(yaml.safe_dump({"cell_types": {
        "kc": "^KC", "mbon": "^MBON", "pam": "^PAM", "ppl1": "^PPL10[1-8]$",
        "apl": "^APL$", "dpm": "^DPM$", "pn": "PN"}}), encoding="utf-8")
    return p


def test_kept_neurons(tmp_path):
    full = full_brain()
    sub = build_mb_circuit(full, cfg(tmp_path))
    kept = sorted(full.root_ids[[PN, KC, MBON, APL, DPM, PAM, PPL1, MPN]].tolist())
    assert sorted(sub.root_ids.tolist()) == kept
    assert "LN1" not in sub.cell_types and "ORN_A" not in sub.cell_types
    assert "B_lPN" not in sub.cell_types and "DNa01" not in sub.cell_types
    assert sub.index_of == {int(r): i for i, r in enumerate(sub.root_ids)}
    assert [sub.cell_types[sub.index_of[int(full.root_ids[i])]] for i in (PN, KC)] == ["A_adPN", "KCab"]


def test_ln_loop_removed_and_kept_synapses_equal(tmp_path):
    full = full_brain()
    sub = build_mb_circuit(full, cfg(tmp_path))
    fd, sd = full.matrix.toarray(), sub.matrix.toarray()
    keep = [full.index_of[int(r)] for r in sub.root_ids]
    np.testing.assert_array_equal(sd, fd[np.ix_(keep, keep)])
    # synapse set equals exactly the full-brain synapses among kept neurons, explicit zero included
    want = {(int(full.root_ids[a]), int(full.root_ids[b]), w) for a, b, w in EDGES
            if a in keep and b in keep}
    m = sub.matrix.tocoo()
    got = {(int(sub.root_ids[a]), int(sub.root_ids[b]), float(w)) for a, b, w in zip(m.row, m.col, m.data)}
    assert got == want
    assert (int(full.root_ids[PN]), int(full.root_ids[LN]), 4.0) not in got
    assert sub.matrix.dtype == np.float32
    assert full.matrix.nnz == len(EDGES)  # base untouched


def test_canonical_csr(tmp_path):
    sub = build_mb_circuit(full_brain(), cfg(tmp_path))
    m = sub.matrix
    assert isinstance(m, csr_matrix) and m.has_sorted_indices and m.has_canonical_format
