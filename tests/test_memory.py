import numpy as np

from flybrain.memory import WordMemory, combined_factor, effective_weights
from test_plasticity import toy

A = np.array([0.5, 0.8, 1.0])
B = np.array([0.6, 1.0, 0.3])


def test_combined_order_independent():
    a, b = WordMemory("a", A), WordMemory("b", B)
    assert np.allclose(combined_factor([a, b], 0.05), combined_factor([b, a], 0.05))
    assert np.allclose(combined_factor([a, b], 0.05), [0.3, 0.8, 0.3])


def test_combined_floor():
    assert combined_factor([WordMemory("a", A), WordMemory("b", B)], 0.4)[2] == 0.4


def test_scale_zero_is_identity():
    w, mc = toy()
    eff = effective_weights(w, [WordMemory("w", A, 0.0)], mc)
    assert np.array_equal(eff.matrix.data, w.matrix.data)


def test_remove_word_restores():
    a, b = WordMemory("a", A), WordMemory("b", B)
    assert np.allclose(combined_factor([a], 0.05), A)
    assert not np.allclose(combined_factor([a, b], 0.05), combined_factor([a], 0.05))


def test_no_memories_returns_base():
    w, mc = toy()
    assert effective_weights(w, [], mc) is w


def test_effective_weights_does_not_mutate_base():
    w, mc = toy()
    before = w.matrix.data.copy()
    eff = effective_weights(w, [WordMemory("a", A)], mc)
    assert np.array_equal(w.matrix.data, before)
    assert eff.root_ids is w.root_ids and eff.index_of is w.index_of and eff.cell_types is w.cell_types


def test_only_syn_pos_changes():
    w, mc = toy()
    eff = effective_weights(w, [WordMemory("a", A)], mc)
    diff = np.flatnonzero(eff.matrix.data != w.matrix.data)
    assert set(diff) <= set(mc.syn_pos.tolist())
    assert np.allclose(eff.matrix.data[mc.syn_pos], w.matrix.data[mc.syn_pos] * A)
    assert (eff.matrix.indices == w.matrix.indices).all()
