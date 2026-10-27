from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flybrain.weights import build_weights, load_weights, save_weights

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "connections_tiny.csv"
REAL_CONNECTIONS = ROOT / "data" / "raw" / "connections_princeton.csv.gz"
REAL_TYPES = ROOT / "data" / "raw" / "consolidated_cell_types.csv.gz"

TYPES = pd.DataFrame({"root_id": [1, 2], "primary_type": ["A", "B"]})


@pytest.fixture
def w():
    return build_weights(pd.read_csv(FIXTURE), TYPES)


def test_pairs_summed_over_neuropils(w):
    assert w.matrix[w.index_of[1], w.index_of[2]] == 10


def test_signs(w):
    i = w.index_of
    assert w.matrix[i[2], i[3]] == -3
    assert w.matrix[i[3], i[1]] == -2
    assert w.matrix[i[1], i[3]] == 5


def test_index_alignment(w):
    assert len(w.root_ids) == 3
    assert w.matrix.shape == (3, 3)
    for r in w.root_ids:
        assert w.root_ids[w.index_of[int(r)]] == r
    assert w.cell_types == ["A", "B", None]


def test_roundtrip(w, tmp_path):
    npz, idx = tmp_path / "w.npz", tmp_path / "idx.parquet"
    save_weights(w, npz, idx)
    w2 = load_weights(npz, idx)
    assert (w.matrix != w2.matrix).nnz == 0
    assert np.array_equal(w.root_ids, w2.root_ids)
    assert w.cell_types == w2.cell_types
    assert w.index_of == w2.index_of


@pytest.mark.slow
def test_real_totals():
    conns = pd.read_csv(REAL_CONNECTIONS)
    types = pd.read_csv(REAL_TYPES, usecols=["root_id", "primary_type"])
    assert conns["syn_count"].sum() == 50_666_648
    w = build_weights(conns, types)
    total = abs(w.matrix).sum()
    print(f"N={len(w.root_ids)} nnz={w.matrix.nnz} abs_total={total:.0f}")
    assert total <= 50_666_648
    assert w.matrix.nnz == 3_732_460
    assert len(w.root_ids) == 138_584
