import dataclasses
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from flybrain import tmaze
from flybrain.memory_config import MemoryConfig
from flybrain.models import SimSettings, Weights
from flybrain.protocol import ProtocolRequest, run_protocol
from flybrain.rate_mb import RateParams, load_rate_params, rate_base, rate_simulator

ROOT = Path(__file__).resolve().parents[1]

# rows: 0-1 PN glomerulus A, 2-3 PN glomerulus B, 4-9 KC (KC9 has no PN input),
#       10 MBON (+1, PAM compartment), 11 MBON (-1, PPL1 compartment), 12 APL, 13 PAM, 14 PPL1
N = 15
PN_A, PN_B = [0, 1], [2, 3]
KCS = list(range(4, 10))
MB0, MB1 = 10, 11
MBONS = [MB0, MB1]
APL, PAM, PPL1 = 12, 13, 14
B_HZ = 12.0

# PN -> KC synapse counts (pre PN, post KC)
PN_KC = {(0, 4): 3, (1, 4): 2,  # KC4: A only, h_A = 1
         (0, 5): 2, (2, 5): 2,  # KC5: A 1/2, B 1/2
         (1, 6): 4,             # KC6: A only, h_A = 1
         (2, 7): 2, (3, 7): 2,  # KC7: B only
         (3, 8): 5}             # KC8: B only


def toy():
    dense = np.zeros((N, N), dtype=np.float32)
    for (p, k), c in PN_KC.items():
        dense[p, k] = c
    for i, kc in enumerate(KCS):
        dense[kc, MB0] = 2 + i  # unequal counts: rate_base must equalise them
        dense[kc, MB1] = 7 - i
        dense[kc, APL] = 4      # KC -> APL: not syn_pos, drives nothing in the rate model
        dense[APL, kc] = -3     # APL -> KC (negative): not used as PN input
    dense[PAM, MB0] = 5
    dense[PPL1, MB1] = 5
    m = csr_matrix(dense)
    m.sort_indices()
    ids = np.arange(2000, 2000 + N, dtype=np.int64)
    types = ["DA1_lPN"] * 2 + ["DL3_lPN"] * 2 + ["KCg-m"] * 6 + ["MBON11", "MBON01", "APL", "PAM01", "PPL101"]
    w = Weights(m, ids, types, {int(r): i for i, r in enumerate(ids)})
    syn_pre = np.repeat(KCS, 2)
    syn_post = np.tile(MBONS, len(KCS))
    pos = []
    for a, b in zip(syn_pre, syn_post):
        lo, hi = m.indptr[a], m.indptr[a + 1]
        pos.append(lo + int(np.where(m.indices[lo:hi] == b)[0][0]))
    mc = MemoryConfig(
        glomeruli=["gA", "gB"], pn_rows={"gA": np.array(PN_A), "gB": np.array(PN_B)},
        kc_rows=np.array(KCS), mbon_rows=np.array(MBONS),
        pam_rows=np.array([PAM]), ppl1_rows=np.array([PPL1]),
        mbon_sign=np.array([1, -1], dtype=np.int8),
        syn_pos=np.array(pos), syn_pre=syn_pre, syn_post=syn_post,
        syn_key=np.stack([ids[syn_pre], ids[syn_post]], axis=1),
        mbon_dans={MB0: (np.array([PAM]), np.array([5.0], dtype=np.float32)),
                   MB1: (np.array([PPL1]), np.array([5.0], dtype=np.float32))},
        params={"odor_rate_hz": 300.0, "kc_threshold_hz": 0.001, "dan_rate_hz": 200.0, "dan_ref_hz": 50.0,
                "dan_min_hz": 5.0, "eta": 0.5, "epsilon": 0.2, "floor": 0.05, "beta": 0.05,
                "test_trials": 10, "trial_ms": 1000.0, "mbon_background_hz": 12.0},
        natural={"reward": "sugar", "punishment": "bitter"},
    )
    return w, mc


def rp(**kw):
    base = dict(theta=0.0, g_apl=0.5, b_hz=B_HZ, w0=1.0, noise_sd=0.1, max_iter=200, tol=1e-9,
                kc_scale_hz=10.0)
    base.update(kw)
    return RateParams(**base)


def sim(inputs, params=None, trials=5, seed=0, weights=None):
    w, mc = toy()
    w = rate_base(w, mc, 1.0) if weights is None else weights
    fn = rate_simulator(mc, params or rp())
    return fn(w, inputs, SimSettings(trials=trials, seed=seed))


ODOR_A = {r: 300.0 for r in PN_A}
ODOR_AB = {r: 300.0 for r in PN_A + PN_B}


def test_pn_drive_only_word_glomeruli():
    out = sim(ODOR_A)
    assert out.trial_hz.shape == (N, 5)
    assert (out.trial_hz[PN_A] > 0).all()
    assert (out.trial_hz[PN_B] == 0).all()
    assert out.mean_hz[PN_A] == pytest.approx([100.0, 100.0], rel=0.2)  # r_PN = 1 + xi, x 100 Hz


def test_kc_sparsity_controlled_by_theta():
    counts = [int((sim(ODOR_A, rp(theta=t, noise_sd=0.0)).mean_hz[KCS] > 0).sum())
              for t in (0.0, 0.2, 0.5, 0.8, 1.2)]
    assert all(a >= b for a, b in zip(counts, counts[1:]))
    assert counts[0] > counts[-1]
    assert counts[-1] == 0


def test_apl_reduces_activity():
    off = sim(ODOR_AB, rp(g_apl=0.0, noise_sd=0.0)).mean_hz[KCS]
    on = sim(ODOR_AB, rp(g_apl=0.5, noise_sd=0.0)).mean_hz[KCS]
    assert (on <= off).all() and on.sum() < off.sum()
    assert (on > 0).sum() <= (off > 0).sum()
    # APL's reported rate (informational): g_APL * mean(r_KC) * kc_scale_hz
    out = sim(ODOR_AB, rp(g_apl=0.5, noise_sd=0.0))
    assert out.mean_hz[APL] == pytest.approx(0.5 * out.mean_hz[KCS].mean())


def test_mbon_baseline_without_odor():
    out = sim({MB0: 12.0, MB1: 12.0}, trials=7)
    assert (out.trial_hz[MBONS] == np.float32(B_HZ)).all()
    assert (out.trial_hz[KCS] == 0).all()
    assert out.mean_hz[MBONS] == pytest.approx([B_HZ, B_HZ])


def test_equal_initial_strength():
    w, mc = toy()
    out = rate_base(w, mc, 2.5)
    assert (out.matrix.data[mc.syn_pos] == np.float32(2.5)).all()
    other = np.ones(len(w.matrix.data), dtype=bool)
    other[mc.syn_pos] = False
    assert np.array_equal(out.matrix.data[other], w.matrix.data[other])
    assert np.array_equal(out.matrix.indices, w.matrix.indices)
    # base untouched, same dtype
    assert not (w.matrix.data[mc.syn_pos] == 2.5).all()
    assert out.matrix.data.dtype == w.matrix.data.dtype
    assert out.root_ids is w.root_ids and out.cell_types is w.cell_types


def test_rate_base_default_w0_from_yaml():
    w, mc = toy()
    w0 = load_rate_params(ROOT / "config" / "memory.yaml").w0
    assert (rate_base(w, mc).matrix.data[mc.syn_pos] == np.float32(w0)).all()


def test_no_kc_active_gives_baseline():
    p = rp(theta=10.0)
    a = sim(ODOR_A, p, trials=10, seed=1)
    b = sim({r: 300.0 for r in PN_B}, p, trials=10, seed=2)
    for out in (a, b):
        assert (out.trial_hz[KCS] == 0).all()
        assert (out.trial_hz[MBONS] == np.float32(B_HZ)).all()
    _, mc = toy()
    assert tmaze.expected_pi(tmaze.drive(a.trial_hz, mc), tmaze.drive(b.trial_hz, mc), 0.05) == 0.0


def test_nonconvergence_raises():
    # bisection cap exhausted before |G| < tol: a clear error, never a hang
    with pytest.raises(RuntimeError, match="converge"):
        sim(ODOR_AB, rp(g_apl=50.0, max_iter=1, tol=1e-15))
    with pytest.raises(RuntimeError, match="converge"):
        sim(ODOR_AB, rp(g_apl=1.0, max_iter=3, tol=1e-12))


def test_large_g_apl_converges():
    # plain iteration oscillates here; the exact solve (ruling R2) converges
    strong = sim(ODOR_A, rp(g_apl=50.0, noise_sd=0.0)).mean_hz[KCS]
    weak = sim(ODOR_A, rp(g_apl=1.0, noise_sd=0.0)).mean_hz[KCS]
    assert np.isfinite(strong).all() and (strong >= 0).all()
    assert (strong > 0).sum() < (weak > 0).sum()  # 2 vs 3 active KCs
    # it is the fixed point: r = max(0, h - theta - g * mean(r)) (r = Hz / kc_scale_hz)
    r = strong / 10.0
    h = np.array([1.0, 0.5, 1.0, 0.0, 0.0, 0.0])  # glomerulus A, no noise
    assert r == pytest.approx(np.maximum(0.0, h - 50.0 * r.mean()), abs=1e-7)


def test_seeded_determinism():
    a, b = sim(ODOR_AB, seed=4), sim(ODOR_AB, seed=4)
    assert np.array_equal(a.trial_hz, b.trial_hz) and np.array_equal(a.mean_hz, b.mean_hz)
    c = sim(ODOR_AB, seed=5)
    assert not np.array_equal(a.trial_hz[PN_A + PN_B], c.trial_hz[PN_A + PN_B])
    # per-fly noise: trials differ within one run
    assert not np.array_equal(a.trial_hz[0, 0], a.trial_hz[0, 1])


def test_ignores_mbon_inputs_and_rate_magnitude():
    a = sim(ODOR_A, seed=3)
    b = sim({**{r: 50.0 for r in PN_A}, MB0: 12.0, MB1: 999.0}, seed=3)
    assert np.array_equal(a.trial_hz, b.trial_hz)
    assert np.array_equal(a.mean_hz, b.mean_hz) and np.array_equal(a.std_hz, b.std_hz)


def test_dan_rates_passthrough():
    out = sim({**ODOR_A, PAM: 200.0})
    assert out.mean_hz[PAM] == pytest.approx(200.0)
    assert (out.trial_hz[PAM] == 200.0).all()
    assert out.mean_hz[PPL1] == 0.0


def test_memory_factors_lower_mbon_rate():
    w, mc = toy()
    base = rate_base(w, mc, 1.0)
    weak = rate_base(w, mc, 1.0)
    weak.matrix.data[mc.syn_pos] *= 0.5
    a, b = sim(ODOR_AB, weights=base, seed=0), sim(ODOR_AB, weights=weak, seed=0)
    assert (b.mean_hz[MBONS] < a.mean_hz[MBONS]).all()
    assert np.array_equal(a.mean_hz[KCS], b.mean_hz[KCS])
    # r_MBON = b + sum_k w * r_KC (r_KC dimensionless = KC Hz / kc_scale_hz)
    assert a.mean_hz[MB0] == pytest.approx(B_HZ + a.mean_hz[KCS].sum() / 10.0, rel=1e-5)


def test_protocol_runs_with_rate_model():
    w, mc = toy()
    base = rate_base(w, mc, 1.0)
    fn = rate_simulator(mc, rp(theta=0.2))
    out = run_protocol(ProtocolRequest("appetitive", "treat", "plain"), base, mc, {}, fn, SimSettings(seed=3))
    f = out["updated"].factors
    active = np.isin(mc.syn_pre, KCS[:5])  # KC9 has no PN input, never active
    pam = mc.syn_post == MB0
    assert (f[active & pam] < 1).all()
    assert (f[~(active & pam)] == 1).all()
    assert "pi" in out["result"]


def test_load_rate_params(tmp_path):
    real = load_rate_params(ROOT / "config" / "memory.yaml")
    assert real.kc_scale_hz == 10.0 and real.max_iter >= 1 and real.tol > 0
    p = tmp_path / "m.yaml"
    p.write_text("rate: {theta: 0.1, g_apl: 2, b_hz: 12, w0: 1.5, noise_sd: 0.1, max_iter: 50, tol: 1.0e-6}\n",
                 encoding="utf-8")
    r = load_rate_params(p)
    assert dataclasses.astuple(r)[:8] == (0.1, 2.0, 12.0, 1.5, 0.1, 50, 1e-6, 10.0)  # kc_scale_hz default
    p.write_text("rate: {theta: 0.1, g_apl: 2, b_hz: 12, w0: 1.5, noise_sd: 0.1, max_iter: 50}\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="rate.tol"):
        load_rate_params(p)
    p.write_text("rate: {theta: 0.1, g_apl: -1, b_hz: 12, w0: 1.5, noise_sd: 0.1, max_iter: 50, tol: 1.0e-6}\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="rate.g_apl"):
        load_rate_params(p)
