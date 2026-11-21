import numpy as np
import pytest
from scipy.sparse import csr_matrix

from flybrain.brain import PARAMS, SimulationTimeout, simulate
from flybrain.models import SimSettings, Weights

FAST = SimSettings(trials=4, sim_ms=500.0, seed=1)


def toy(n, edges):
    """edges: list of (pre, post, signed synapse count)."""
    pre, post, w = zip(*edges) if edges else ((), (), ())
    m = csr_matrix((np.array(w, np.float32), (pre, post)), shape=(n, n), dtype=np.float32)
    ids = np.arange(100, 100 + n, dtype=np.int64)
    return Weights(m, ids, [None] * n, {int(r): i for i, r in enumerate(ids)})


def test_params_match_spec():
    assert PARAMS["v_rest_mv"] == -52.0 and PARAMS["v_reset_mv"] == -52.0
    assert PARAMS["v_th_mv"] == -45.0
    assert PARAMS["w_syn_mv"] == 0.275
    assert PARAMS["w_poisson_mv"] == pytest.approx(0.275 * 250)


def test_no_input_no_spikes():
    r = simulate(toy(3, [(0, 1, 1000.0), (1, 2, 1000.0)]), {}, FAST)
    assert r.mean_hz.shape == (3,) and r.std_hz.shape == (3,)
    assert np.all(r.mean_hz == 0)


def test_excitatory_chain():
    w = toy(3, [(0, 1, 1000.0), (1, 2, 1000.0)])
    r = simulate(w, {0: 200.0}, FAST)
    assert r.mean_hz[0] > 0 and r.mean_hz[1] > 0 and r.mean_hz[2] > 0
    # driving C's upstream is what makes B and C fire
    r0 = simulate(w, {}, FAST)
    assert r0.mean_hz[1] == 0 and r0.mean_hz[2] == 0


def test_inhibition_silences():
    D, E, I = 0, 1, 2
    w_exc = toy(3, [(D, E, 1000.0)])
    w_inh = toy(3, [(D, E, 1000.0), (I, E, -1000.0)])
    base = simulate(w_exc, {D: 200.0, I: 200.0}, FAST).mean_hz[E]
    inhib = simulate(w_inh, {D: 200.0, I: 200.0}, FAST).mean_hz[E]
    assert base > 0
    assert inhib < 0.5 * base


def test_deterministic():
    w = toy(3, [(0, 1, 1000.0), (1, 2, 1000.0)])
    a = simulate(w, {0: 100.0}, FAST)
    b = simulate(w, {0: 100.0}, FAST)
    np.testing.assert_array_equal(a.mean_hz, b.mean_hz)
    np.testing.assert_array_equal(a.std_hz, b.std_hz)


def test_timeout():
    w = toy(3, [(0, 1, 1000.0)])
    with pytest.raises(SimulationTimeout):
        simulate(w, {0: 200.0}, SimSettings(deadline_s=0))


def _dense_reference(weights, inputs, s):
    """Literal per-step port of the Brian2 schedule (state update -> threshold ->
    synapses/Poisson -> reset) on dense float64 arrays, used to check the fast
    event-driven simulator. Draws random numbers in the same order."""
    p = PARAMS
    N, T = weights.matrix.shape[0], s.trials
    dt = s.dt_ms
    W = weights.matrix.toarray().astype(np.float64) * p["w_syn_mv"]
    D = int(round(p["delay_ms"] / dt))
    ref = np.full(N, int((p["t_ref_ms"] + 1e-3 * dt) / dt))
    rows = np.array(list(inputs), dtype=np.int64)
    prob = np.array([inputs[r] for r in rows]) * dt / 1000.0
    ref[rows] = 0
    am, ag = np.exp(-dt / p["tau_m_ms"]), np.exp(-dt / p["tau_syn_ms"])
    c = p["tau_syn_ms"] / (p["tau_syn_ms"] - p["tau_m_ms"]) * (ag - am)
    v = np.full((N, T), p["v_rest_mv"])
    g = np.zeros((N, T))
    last = np.full((N, T), -(10**9))
    counts = np.zeros((N, T))
    buf = np.zeros((D, N, T))
    rng = np.random.default_rng(s.seed)
    for k in range(int(round(s.sim_ms / dt))):
        nr = (k - last) >= ref[:, None]
        v_new = p["v_rest_mv"] + (v - p["v_rest_mv"]) * am + g * c
        v = np.where(nr, v_new, v)
        g = np.where(nr, g * ag, g)
        spk = (v > p["v_th_mv"]) & nr
        g += buf[k % D]
        buf[k % D] = W.T @ spk.astype(np.float64)
        if rows.size:
            hit = rng.random((rows.size, T)) < prob[:, None]
            v[rows] += p["w_poisson_mv"] * hit
        v[spk] = p["v_reset_mv"]
        g[spk] = 0
        last[spk] = k
        counts += spk
    return counts.mean(axis=1) / (s.sim_ms / 1000.0)


def test_matches_dense_reference():
    rng = np.random.default_rng(7)
    n = 40
    edges = {}
    for a, b in rng.integers(0, n, size=(200, 2)):
        if a != b:
            sign = 1 if rng.random() < 0.75 else -1
            edges[(int(a), int(b))] = float(rng.integers(20, 400)) * sign
    w = toy(n, [(a, b, x) for (a, b), x in edges.items()])
    inputs = {0: 200.0, 1: 150.0, 2: 50.0}
    s = SimSettings(trials=3, sim_ms=300.0, seed=3)
    fast = simulate(w, inputs, s).mean_hz
    ref = _dense_reference(w, inputs, s)
    assert (ref > 0).sum() > 5  # network is actually active
    np.testing.assert_allclose(fast, ref, atol=1e-9)


def test_trial_hz_shape_and_mean():
    w = toy(3, [(0, 1, 1000.0), (1, 2, 1000.0)])
    r = simulate(w, {0: 150.0}, FAST)
    assert r.trial_hz.shape == (3, FAST.trials)
    assert r.trial_hz.dtype == np.float32
    np.testing.assert_allclose(r.trial_hz.mean(axis=1), r.mean_hz, rtol=1e-6)
    np.testing.assert_allclose(r.trial_hz.std(axis=1), r.std_hz, rtol=1e-5, atol=1e-5)


def test_bin_counts_shape_and_total():
    from flybrain.brain import BIN_MS
    assert BIN_MS == 50.0
    w = toy(3, [(0, 1, 1000.0), (1, 2, 1000.0)])
    s = SimSettings(trials=3, sim_ms=120.0, seed=1)
    r = simulate(w, {0: 200.0}, s)
    assert r.bin_counts.shape == (3, 3)  # ceil(120 / 50)
    spikes = np.rint(r.trial_hz.astype(np.float64) * (s.sim_ms / 1000.0)).sum(axis=1)
    np.testing.assert_array_equal(r.bin_counts.sum(axis=1), spikes)
    assert r.bin_counts[0].min() > 0  # the driven neuron fires in every bin


def test_bins_follow_time():
    # B only fires once A drives it: its first spikes can't come before A's
    w = toy(2, [(0, 1, 1000.0)])
    r = simulate(w, {0: 300.0}, SimSettings(trials=2, sim_ms=500.0, seed=2))
    first = lambda row: int(np.argmax(row > 0))
    assert first(r.bin_counts[1]) >= first(r.bin_counts[0])


def test_no_input_bins_all_zero():
    r = simulate(toy(3, [(0, 1, 1000.0)]), {}, SimSettings(trials=2, sim_ms=100.0, seed=1))
    assert r.bin_counts.shape == (3, 2) and r.bin_counts.sum() == 0
