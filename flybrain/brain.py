"""Whole-brain leaky integrate-and-fire simulator (port of Shiu et al. 2024).

Reference: https://github.com/philshiu/Drosophila_brain_model, commit
91bdd1e7dcf193f3e7ca5a8933497fcef63b7960, file model.py ("repo model.py:L").

Model (repo model.py:44-52, 85-92, 175):
    dv/dt = (v_0 - v + g) / t_mbr   (unless refractory)
    dg/dt = -g / tau                (unless refractory)
    spike when v > v_th; reset v = v_rst, g = 0; refractory t_rfc
    on presynaptic spike, after t_dly: g_post += w_syn * signed_syn_count
    Poisson input: v += w_syn * f_poi per event; Poisson targets have rfc = 0
Brian2 integrates this with method='linear' (repo model.py:163), i.e. the exact
solution of the linear ODE over each dt, and runs each step in the order
state update -> threshold -> synapses (delayed spikes, PoissonInput) -> reset.

Speed: between inputs a neuron's state follows a closed form, and
    v(t) - v_0 <= max(0, (v - v_0) + max(g, 0) * tau / (t_mbr - tau))
so a neuron whose bound is below threshold cannot spike until new input reaches
it. Only those "hot" neurons are stepped every dt; the rest are advanced lazily
with the exact multi-step propagator when input arrives. Synaptic propagation
only reads the CSR rows of neurons that spiked. This gives the same spikes as
stepping every neuron (tests/test_brain.py::test_matches_dense_reference).
"""
import time

import numpy as np

from flybrain.models import FiringRates, SimSettings, Weights

BIN_MS = 50.0  # spike-count bins for the brain map (design 2026-11-21-brain-map)

PARAMS = {
    "v_rest_mv": -52.0,  # repo model.py:22 v_0
    "v_reset_mv": -52.0,  # repo model.py:23 v_rst
    "v_th_mv": -45.0,  # repo model.py:24 v_th
    "tau_m_ms": 20.0,  # repo model.py:25 t_mbr
    "tau_syn_ms": 5.0,  # repo model.py:28 tau
    "t_ref_ms": 2.2,  # repo model.py:31 t_rfc
    "delay_ms": 1.8,  # repo model.py:34 t_dly
    "w_syn_mv": 0.275,  # repo model.py:37 w_syn
    "f_poisson": 250,  # repo model.py:41 f_poi
    # repo model.py:90 weight=w_syn*f_poi, added to v (target_var='v', :87),
    # not to g as the task brief's pseudo-code had it.
    "w_poisson_mv": 0.275 * 250,
}

_THRESHOLD_MARGIN_MV = 1e-3  # float32 safety margin on the "can it spike?" bound


class SimulationTimeout(RuntimeError):
    pass


def _steps(t_ms: float, dt_ms: float) -> int:
    # Brian2's timestep(): int((t + 1e-3 * dt) / dt)
    return int((t_ms + 1e-3 * dt_ms) / dt_ms)


def simulate(weights: Weights, inputs: dict, settings: SimSettings) -> FiringRates:
    start = time.perf_counter()

    def check_deadline():
        if time.perf_counter() - start > settings.deadline_s:
            raise SimulationTimeout(f"simulation exceeded {settings.deadline_s} s")

    check_deadline()
    p = PARAMS
    csr = weights.matrix.tocsr()
    N = csr.shape[0]
    T = int(settings.trials)
    dt = float(settings.dt_ms)
    n_steps = int(round(settings.sim_ms / dt))
    D = _steps(p["delay_ms"], dt)
    if D < 1:
        raise ValueError("synaptic delay must be at least one time step")
    ref_steps = _steps(p["t_ref_ms"], dt)
    v0 = np.float32(p["v_rest_mv"])
    v_th = np.float32(p["v_th_mv"])
    v_rst = np.float32(p["v_reset_mv"])
    w_poi = np.float32(p["w_poisson_mv"])
    tm, ts = p["tau_m_ms"], p["tau_syn_ms"]
    hot_gap = np.float32(p["v_th_mv"] - p["v_rest_mv"] - _THRESHOLD_MARGIN_MV)
    k_bound = np.float32(ts / (tm - ts))  # bound needs tau_m > tau_syn

    # Exact propagator over d steps (Brian2 method='linear'), d = 0..n_steps+1.
    span = np.arange(n_steps + 2) * dt
    am = np.exp(-span / tm)
    ag = np.exp(-span / ts)
    cg = ts / (ts - tm) * (ag - am)
    am, ag, cg = am.astype(np.float32), ag.astype(np.float32), cg.astype(np.float32)

    indptr = csr.indptr.astype(np.int64)
    indices = csr.indices.astype(np.int64)
    w_mv = (csr.data.astype(np.float64) * p["w_syn_mv"]).astype(np.float32)

    rows = np.array([int(r) for r in inputs], dtype=np.int64)
    rates = np.array([float(inputs[r]) for r in inputs], dtype=np.float64)
    if rows.size and (rows.min() < 0 or rows.max() >= N):
        raise IndexError("input row out of range")
    if np.any(rates < 0):
        raise ValueError("input rates must be non-negative")
    prob = (rates * dt / 1000.0)[:, None]
    stim_flat = rows[:, None] * T + np.arange(T)[None, :]  # [S, T]

    # After a spike the state stays frozen through step k + hold. Poisson
    # targets have rfc = 0 (repo model.py:92) and integrate on the next step.
    hold = np.full(N, max(ref_steps - 1, 0), dtype=np.int64)
    hold[rows] = 0

    # Flat float32 state over (neuron, trial): flat = neuron * T + trial.
    M = N * T
    v = np.full(M, v0, dtype=np.float32)
    g = np.zeros(M, dtype=np.float32)
    last = np.full(M, -1, dtype=np.int64)  # step at which the stored state is valid
    counts = np.zeros(M, dtype=np.int32)
    n_bins = max(1, int(np.ceil(settings.sim_ms / BIN_MS)))
    bins = np.zeros((N, n_bins), dtype=np.uint16)  # spikes per neuron per bin, all trials
    empty = np.empty(0, dtype=np.int64)
    ring = [empty] * D  # spikes waiting for their synaptic delay
    hot = empty  # indices that are stepped every dt
    is_hot = np.zeros(M, dtype=bool)
    stamp = np.zeros(M, dtype=np.int64)  # scratch for de-duplication
    rng = np.random.default_rng(settings.seed)

    def advance(idx, k):
        dd = k - last[idx]
        move = dd > 0  # dd <= 0: refractory, state frozen
        if not move.all():
            idx, dd = idx[move], dd[move]
        if idx.size:
            x = v[idx] - v0
            gg = g[idx]
            v[idx] = v0 + x * am[dd] + gg * cg[dd]
            g[idx] = gg * ag[dd]
            last[idx] = k

    for k in range(n_steps):
        if k % 500 == 0:
            check_deadline()

        # 1. state update + threshold (only hot neurons can cross)
        if hot.size:
            eligible = last[hot] < k  # not refractory at step k
            advance(hot, k)
            cand = hot[eligible]
            spk = cand[v[cand] > v_th]
        else:
            spk = empty

        # 2a. synapses: deliver spikes from step k - D (repo model.py:175)
        touched = []
        slot = k % D
        src = ring[slot]
        if src.size:
            pre = src // T
            starts = indptr[pre]
            lens = indptr[pre + 1] - starts
            total = int(lens.sum())
            if total:
                offs = np.cumsum(lens) - lens
                pos = np.repeat(starts - offs, lens) + np.arange(total)
                tgt = indices[pos] * T + np.repeat(src % T, lens)
                advance(tgt, k)  # duplicates are fine: same old state, same result
                np.add.at(g, tgt, w_mv[pos])
                touched.append(tgt)
        ring[slot] = spk

        # 2b. Poisson input onto v (repo model.py:85-91)
        if rows.size:
            hits = stim_flat[rng.random(stim_flat.shape) < prob]
            if hits.size:
                advance(hits, k)
                v[hits] += w_poi
                touched.append(hits)

        # 3. reset (repo model.py:52)
        if spk.size:
            v[spk] = v_rst
            g[spk] = 0
            last[spk] = k + hold[spk // T]
            counts[spk] += 1
            np.add.at(bins[:, min(int(k * dt // BIN_MS), n_bins - 1)], spk // T, 1)

        # 4. hot set = neurons whose bound still reaches threshold
        #    (is_hot + stamp give O(n) de-duplication; sorting here dominated runtime)
        if touched:
            new = np.concatenate(touched) if len(touched) > 1 else touched[0]
            new = new[~is_hot[new]]
            if new.size:
                order = np.arange(new.size)
                stamp[new] = order
                new = new[stamp[new] == order]  # keep one copy of each index
                is_hot[new] = True
                hot = np.concatenate([hot, new])
        if hot.size:
            keep = (v[hot] - v0) + np.maximum(g[hot], 0) * k_bound > hot_gap
            is_hot[hot[~keep]] = False
            hot = hot[keep]

    rate = counts.reshape(N, T).astype(np.float64) / (settings.sim_ms / 1000.0)
    # repo utils.py:60-66 get_rate: mean and np.std (ddof=0) across trials
    return FiringRates(
        mean_hz=rate.mean(axis=1), std_hz=rate.std(axis=1), trial_hz=rate.astype(np.float32),
        bin_counts=bins,
    )
