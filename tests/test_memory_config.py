from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.sparse import csr_matrix

from flybrain.memory_config import load_memory_config
from flybrain.models import Weights

ROOT = Path(__file__).resolve().parents[1]
REAL_YAML = ROOT / "config" / "memory.yaml"
WEIGHTS = ROOT / "data" / "processed" / "brain_weights.npz"
INDEX = ROOT / "data" / "processed" / "neuron_index.parquet"

# toy rows
ORN_A, ORN_V, KC1, KC2, MB1, MB2, PAM, PPL, PN_A, ORN_VM6L, PN_VM6, ORN_B, PN_AB = range(13)
TYPES = ["ORN_A", "ORN_V", "KCab", "KCg-m", "MBON01", "MBON11", "PAM01", "PPL101",
         "A_adPN", "ORN_VM6l", "VM6_adPN", "ORN_B", "A+B_lPN"]


def toy_weights():
    edges = [
        (ORN_A, KC1, 10.0),
        (KC1, MB1, 5.0),  # kept
        (KC1, MB2, -3.0),  # inhibitory KC->MBON: excluded
        (KC1, KC2, 7.0),  # KC->KC: excluded
        (KC2, MB1, 0.0),  # explicit zero: excluded
        (KC2, MB2, 4.0),  # kept
        (PAM, MB1, 6.0),  # DAN 6 synapses: included
        (PPL, MB1, 4.0),  # DAN 4 synapses: excluded at threshold 5
        (PPL, MB2, 6.0),  # included
        (PAM, MB2, 4.0),  # excluded
    ]
    pre, post, w = zip(*edges)
    n = len(TYPES)
    m = csr_matrix((np.array(w, np.float32), (pre, post)), shape=(n, n))
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    return Weights(m, ids, list(TYPES), {int(r): i for i, r in enumerate(ids)})


def toy_config():
    return {
        "glomeruli": {
            "exclude": [{"name": "V", "reason": "CO2 glomerulus (innate avoidance)"}],
        },
        "cell_types": {"kc": "^KC", "mbon": "^MBON", "pam": "^PAM", "ppl1": "^PPL10[1-8]$"},
        "pn_mapping": {
            "pattern": r"^([A-Za-z0-9]+)_[a-z0-9]*PN\d*$",
            "aliases": {"VM6l": "VM6"},
        },
        "mbon_sign": {
            "MBON01": {"sign": -1, "citation": "toy"},
            "MBON11": {"sign": 1, "citation": "toy"},
        },
        "params": {
            "odor_rate_hz": 100,
            "kc_threshold_hz": 2,
            "dan_rate_hz": 200,
            "dan_ref_hz": 50,
            "dan_min_hz": 5,
            "dan_min_synapses": 5,
            "eta": 0.5,
            "epsilon": 0.2,
            "floor": 0.05,
            "beta": 0.05,
            "test_trials": 10,
            "trial_ms": 1000,
            "mbon_background_hz": 0,
        },
        "natural": {"reward": "sugar", "punishment": "bitter"},
    }


def write(tmp_path, cfg):
    p = tmp_path / "memory.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


@pytest.fixture
def mcfg(tmp_path):
    return load_memory_config(write(tmp_path, toy_config()), toy_weights())


def test_pool_excludes(mcfg):
    # pool = ORN_ glomeruli (A, B, VM6l) minus V; B has no uniglomerular PN -> dropped, warned
    assert mcfg.glomeruli == ["A", "VM6l"]
    assert list(mcfg.pn_rows) == ["A", "VM6l"]
    np.testing.assert_array_equal(mcfg.pn_rows["A"], [PN_A])  # A+B_lPN is not uniglomerular
    np.testing.assert_array_equal(mcfg.pn_rows["VM6l"], [PN_VM6])  # alias VM6l -> VM6_adPN
    assert any("B" in w and "no uniglomerular PN" in w for w in mcfg.warnings)


def test_pool_from_receptor_types(tmp_path):
    """The MB circuit has no receptor neurons; the pool comes from the full index's types."""
    w = toy_weights()
    circuit_types = [None if t.startswith("ORN_") else t for t in TYPES]
    sub = Weights(w.matrix, w.root_ids, circuit_types, w.index_of)
    m = load_memory_config(write(tmp_path, toy_config()), sub, receptor_types=TYPES)
    assert m.glomeruli == ["A", "VM6l"]
    np.testing.assert_array_equal(m.pn_rows["A"], [PN_A])
    with pytest.raises(ValueError, match="glomeruli"):
        load_memory_config(write(tmp_path, toy_config()), sub)


def test_rows_resolved(mcfg):
    np.testing.assert_array_equal(mcfg.kc_rows, [KC1, KC2])
    np.testing.assert_array_equal(mcfg.mbon_rows, [MB1, MB2])
    np.testing.assert_array_equal(mcfg.pam_rows, [PAM])
    np.testing.assert_array_equal(mcfg.ppl1_rows, [PPL])
    np.testing.assert_array_equal(mcfg.mbon_sign, [-1, 1])


def test_syn_pos_only_kc_to_mbon_positive(mcfg):
    w = toy_weights()
    data = w.matrix.data
    assert np.all(data[mcfg.syn_pos] > 0)
    assert mcfg.syn_pos.size == 2
    np.testing.assert_array_equal(mcfg.syn_pre, [KC1, KC2])
    np.testing.assert_array_equal(mcfg.syn_post, [MB1, MB2])
    np.testing.assert_array_equal(data[mcfg.syn_pos], [5.0, 4.0])
    # positions are consistent with the CSR structure
    np.testing.assert_array_equal(w.matrix.indices[mcfg.syn_pos], mcfg.syn_post)
    assert np.all(np.diff(mcfg.syn_pos) > 0)  # CSR order
    assert mcfg.syn_key.dtype == np.int64 and mcfg.syn_key.shape == (2, 2)
    np.testing.assert_array_equal(mcfg.syn_key, [[1000 + KC1, 1000 + MB1], [1000 + KC2, 1000 + MB2]])


def test_mbon_dans_threshold(mcfg):
    rows, wts = mcfg.mbon_dans[MB1]
    np.testing.assert_array_equal(rows, [PAM])  # PPL101 has 4 < 5 synapses
    np.testing.assert_array_equal(wts, [6.0])
    rows, wts = mcfg.mbon_dans[MB2]
    np.testing.assert_array_equal(rows, [PPL])  # PAM has 4 < 5 synapses
    np.testing.assert_array_equal(wts, [6.0])


def test_mbon_without_dan_is_warned(tmp_path):
    cfg = toy_config()
    cfg["params"]["dan_min_synapses"] = 7
    m = load_memory_config(write(tmp_path, cfg), toy_weights())
    assert m.mbon_dans == {}
    assert any(str(1000 + MB1) in w for w in m.warnings)
    assert any(str(1000 + MB2) in w for w in m.warnings)


def test_params_loaded(mcfg):
    assert mcfg.params["eta"] == 0.5 and mcfg.params["test_trials"] == 10
    assert mcfg.params["mbon_background_hz"] == 0.0
    assert mcfg.natural == {"reward": "sugar", "punishment": "bitter"}


def test_missing_key_raises(tmp_path):
    cfg = toy_config()
    del cfg["params"]["eta"]
    with pytest.raises(ValueError, match=r"params\.eta"):
        load_memory_config(write(tmp_path, cfg), toy_weights())


@pytest.mark.parametrize(
    "path,value",
    [
        (("params", "floor"), 0),
        (("params", "eta"), "fast"),
        (("params", "test_trials"), 2.5),
        (("params", "mbon_background_hz"), -1),
        (("mbon_sign", "MBON01", "sign"), 2),
    ],
)
def test_invalid_value_raises(tmp_path, path, value):
    cfg = toy_config()
    node = cfg
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=".".join(path).replace(".", r"\.")):
        load_memory_config(write(tmp_path, cfg), toy_weights())


def test_unknown_exclusion_raises(tmp_path):
    cfg = toy_config()
    cfg["glomeruli"]["exclude"].append({"name": "DA9", "reason": "typo"})
    with pytest.raises(ValueError, match="glomeruli.exclude"):
        load_memory_config(write(tmp_path, cfg), toy_weights())


def test_missing_sign_entry_is_zero_and_warned(tmp_path):
    cfg = toy_config()
    del cfg["mbon_sign"]["MBON11"]
    m = load_memory_config(write(tmp_path, cfg), toy_weights())
    np.testing.assert_array_equal(m.mbon_sign, [-1, 0])
    assert any("MBON11" in w for w in m.warnings)


def test_non_canonical_matrix_raises(tmp_path):
    w = toy_weights()
    w.matrix.has_sorted_indices = False
    with pytest.raises(ValueError, match="canonical"):
        load_memory_config(write(tmp_path, toy_config()), w)


@pytest.mark.skipif(not (WEIGHTS.exists() and INDEX.exists()), reason="real weights not built")
def test_real_config_loads():
    from flybrain.weights import load_weights

    w = load_weights(WEIGHTS, INDEX)
    m = load_memory_config(REAL_YAML, w)
    assert len(m.glomeruli) >= 40
    assert "V" not in m.glomeruli and "DA1" not in m.glomeruli
    assert m.kc_rows.size == 5177
    assert m.ppl1_rows.size == 16
    assert (m.mbon_sign == 1).any() and (m.mbon_sign == -1).any()
    assert set(m.pn_rows) == set(m.glomeruli) and len(m.glomeruli) >= 45
    np.testing.assert_array_equal(m.pn_rows["VM6l"], m.pn_rows["VM6v"])
    for g, rows in m.pn_rows.items():
        assert rows.size and all(w.cell_types[r].split("_")[0] in (g, "VM6") for r in rows)
    assert np.all(w.matrix.data[m.syn_pos] > 0)
    for j in m.mbon_rows:
        root = str(int(w.root_ids[j]))
        assert int(j) in m.mbon_dans or any(root in s for s in m.warnings)


# --- valence_rule: dan_identity (spec §15.1) ----------------------------------------
def dan_weights(pq):
    """Toy circuit: 1 KC, PAM01, PPL101, PPL102, and one MBON per (P, Q) in `pq`,
    where P = PAM01 synapses and Q = PPL1 synapses (split across PPL101/PPL102)."""
    types = ["ORN_A", "A_adPN", "KCab", "PAM01", "PPL101", "PPL102", "ORN_V"]
    first = len(types)
    types += [f"MBON{i + 1:02d}" for i in range(len(pq))]
    edges = [(0, 1, 5.0), (1, 2, 5.0)]
    for k, (p, q) in enumerate(pq):
        mb = first + k
        edges.append((2, mb, 3.0))
        if p:
            edges.append((3, mb, float(p)))
        if q:  # split Q over two PPL1 neurons so the per-MBON sum is tested
            edges.append((4, mb, float(q - q // 2)))
            if q // 2:
                edges.append((5, mb, float(q // 2)))
    pre, post, w = zip(*edges)
    n = len(types)
    m = csr_matrix((np.array(w, np.float32), (pre, post)), shape=(n, n))
    m.sort_indices()
    ids = np.arange(2000, 2000 + n, dtype=np.int64)
    return Weights(m, ids, types, {int(r): i for i, r in enumerate(ids)})


def dan_config():
    cfg = toy_config()
    cfg["valence_rule"] = "dan_identity"
    cfg["mbon_sign"] = {"MBON01": {"sign": 1, "citation": "reference only; ignored by dan_identity"}}
    return cfg


def test_dan_identity_signs(tmp_path):
    #       PAM>PPL1  PPL1>PAM  tie      P+Q<5   P only  Q only  P+Q==5 tie-free
    pq = [(10, 3), (2, 9), (6, 6), (2, 2), (5, 0), (0, 7), (3, 2)]
    m = load_memory_config(write(tmp_path, dan_config()), dan_weights(pq))
    np.testing.assert_array_equal(m.mbon_sign, [-1, 1, 0, 0, -1, 1, -1])
    np.testing.assert_array_equal(m.mbon_pq, pq)
    assert m.valence_rule == "dan_identity"


def test_dan_identity_ignores_table(tmp_path):
    # the Aso table says MBON01 +1; the connectome says PAM-dominated -> -1
    m = load_memory_config(write(tmp_path, dan_config()), dan_weights([(8, 1)]))
    np.testing.assert_array_equal(m.mbon_sign, [-1])


def test_dan_identity_below_five_is_zero(tmp_path):
    m = load_memory_config(write(tmp_path, dan_config()), dan_weights([(4, 0), (0, 4), (3, 1)]))
    np.testing.assert_array_equal(m.mbon_sign, [0, 0, 0])
    assert any("sign 0" in w for w in m.warnings)


def test_valence_rule_default_and_invalid(tmp_path):
    m = load_memory_config(write(tmp_path, toy_config()), toy_weights())
    assert m.valence_rule == "aso_table"
    np.testing.assert_array_equal(m.mbon_pq, [[6, 4], [4, 6]])  # recorded for both rules
    cfg = toy_config()
    cfg["valence_rule"] = "vibes"
    with pytest.raises(ValueError, match="valence_rule"):
        load_memory_config(write(tmp_path, cfg), toy_weights())
