"""Calibrate the memory params (config/memory.yaml `params`) on the real connectome.

Prints (Task 5, spec §1 validation gate):
  1. KC active fraction for 5 fixed words across odor_rate_hz.
  2. DAN rates in optogenetic and natural modes.
  3. Appetitive PI (CS+ vs air) after 6 pairings across eta (and each beta).
  4. Naive |PI| over 5 fixed word pairs across beta.
  5. Wall time per training trial.

All runs use fixed seeds (SEED below), so the output is deterministic.

HISTORICAL: the default whole-brain mode and `--mb` (spiking) reproduce the findings tables
only with the spiking-era values in git history (commits 7fd7b7d / 0b98c9c); the current
config/memory.yaml is calibrated for the rate model (`--rate`).

    .venv/Scripts/python scripts/calibrate_memory.py          # whole brain (Task 5 probe)
    .venv/Scripts/python scripts/calibrate_memory.py --mb     # memory-centre circuit (spec §14)
    .venv/Scripts/python scripts/calibrate_memory.py --rate   # rate model (spec §16), naive flies only

--mb mode chooses, in order (task-5b brief): odor_rate_hz (lowest giving 5-10% active
KCs for all 5 words), mbon_background_hz (naive MBON mean rate, no odor, inside
params.mbon_spontaneous_target_hz, closest to its middle), beta (naive expected
|PI| < 0.15 for 5 pairs), then eta (appetitive expected PI), with aversive,
extinction and specificity checked under those values. It also prints a per-MBON-type
table (odor-evoked rate change and dopamine compartment) that explains the drive.
"""
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from flybrain import tmaze  # noqa: E402
from flybrain.brain import simulate  # noqa: E402
from flybrain.channels import load_config  # noqa: E402
from flybrain.memory import effective_weights  # noqa: E402
from flybrain.memory_config import load_memory_config  # noqa: E402
from flybrain.models import SimSettings  # noqa: E402
from flybrain.odor import odor_code, odor_inputs  # noqa: E402
from flybrain.mb_circuit import build_mb_circuit  # noqa: E402
from flybrain.protocol import ProtocolRequest, _merge, _test_drive, background, run_protocol  # noqa: E402
from flybrain.weights import load_weights  # noqa: E402

WEIGHTS = PROJECT_ROOT / "data" / "processed" / "brain_weights.npz"
INDEX = PROJECT_ROOT / "data" / "processed" / "neuron_index.parquet"
MEMORY = PROJECT_ROOT / "config" / "memory.yaml"
CHANNELS = PROJECT_ROOT / "config" / "channels.yaml"

SEED = 0
KC_WORDS = ["treat", "apple", "danger", "water", "music"]
NAIVE_PAIRS = [("apple", "pear"), ("cat", "dog"), ("sun", "moon"), ("red", "blue"), ("bread", "salt")]
ODOR_RATES = [50, 100, 150, 200, 300]
LOW_RATES = [5, 20]  # diagnostic only: below the brief's sweep
ETAS = [0.1, 0.3, 0.5, 0.8]
BETAS = [0.01, 0.03, 0.1, 0.3]
CS_PLUS = "treat"


def with_params(mcfg, **kw):
    return dataclasses.replace(mcfg, params={**mcfg.params, **kw})


def main() -> None:
    t0 = time.perf_counter()
    weights = load_weights(WEIGHTS, INDEX)
    mcfg = load_memory_config(MEMORY, weights)
    channels = load_config(CHANNELS, weights.index_of)
    base_settings = SimSettings(seed=SEED, deadline_s=600.0)
    one = dataclasses.replace(base_settings, trials=1, sim_ms=float(mcfg.params["trial_ms"]))
    print(f"loaded in {time.perf_counter() - t0:.1f} s; KCs={len(mcfg.kc_rows)} "
          f"KC->MBON synapses={len(mcfg.syn_pos)} seed={SEED}", flush=True)
    print(f"params: {mcfg.params}", flush=True)

    # 1. KC active fraction -------------------------------------------------------
    thr = mcfg.params["kc_threshold_hz"]
    print(f"\n== 1. KC active fraction (rate >= {thr:g} Hz), 1 trial x {one.sim_ms:g} ms ==", flush=True)
    rates = LOW_RATES + ODOR_RATES
    print("word      code                        " + " ".join(f"{r:>6}Hz" for r in rates), flush=True)
    active_sets = {}
    for word in KC_WORDS:
        row = []
        for r in rates:
            out = simulate(weights, odor_inputs(word, mcfg, r), one)
            act = out.mean_hz[mcfg.kc_rows] >= thr
            active_sets[(word, r)] = act
            row.append(f"{act.mean():8.3f}")
        print(f"{word:<9} {str(odor_code(word, mcfg.glomeruli)):<27} " + " ".join(row), flush=True)
    air = simulate(weights, {}, one)
    print(f"air (no input): {np.mean(air.mean_hz[mcfg.kc_rows] >= thr):.3f}", flush=True)
    r0 = int(mcfg.params["odor_rate_hz"])
    if all((w, r0) in active_sets for w in KC_WORDS):
        print(f"pairwise Jaccard of active KC sets at {r0} Hz (odor specificity of the KC code):")
        for i, a in enumerate(KC_WORDS):
            for b in KC_WORDS[i + 1:]:
                x, y = active_sets[(a, r0)], active_sets[(b, r0)]
                print(f"  {a}/{b}: {np.sum(x & y) / max(1, np.sum(x | y)):.3f}")

    # 2. DAN rates ---------------------------------------------------------------
    print("\n== 2. DAN rates during a pairing trial (CS+ = 'treat') ==", flush=True)
    odor = odor_inputs(CS_PLUS, mcfg)
    for signal, rows in (("reward", mcfg.pam_rows), ("punishment", mcfg.ppl1_rows)):
        opto = {**odor, **{int(r): float(mcfg.params["dan_rate_hz"]) for r in rows}}
        out = simulate(weights, opto, one)
        print(f"optogenetic {signal:<10} {'PAM' if signal == 'reward' else 'PPL1'} mean "
              f"{out.mean_hz[rows].mean():7.1f} Hz", flush=True)
    for signal, rows in (("reward", mcfg.pam_rows), ("punishment", mcfg.ppl1_rows)):
        req = ProtocolRequest("appetitive" if signal == "reward" else "aversive", CS_PLUS,
                              mode="natural", pairings=1)
        res = run_protocol(req, weights, mcfg, {}, simulate, base_settings, channels_cfg=channels)
        print(f"natural     {signal:<10} ({mcfg.natural[signal]} high) DAN mean "
              f"{res['trials'][0]['dan_hz']:7.1f} Hz flags={res['result']['flags']}", flush=True)
    print(f"odor alone: PAM {simulate(weights, odor, one).mean_hz[mcfg.pam_rows].mean():.1f} Hz", flush=True)

    # 3. Appetitive PI vs eta ------------------------------------------------------
    print("\n== 3. Appetitive PI (CS+ 'treat' vs air) after 6 pairings ==", flush=True)
    naive_cs = _test_drive(CS_PLUS, weights, mcfg, simulate, base_settings, SEED)
    air_drive = _test_drive(None, weights, mcfg, simulate, base_settings, SEED + 1)
    print(f"naive drive CS+ mean {naive_cs.mean():.2f} (sd {naive_cs.std():.2f}); "
          f"air mean {air_drive.mean():.2f}", flush=True)
    print("eta    mean drive  delta   " + " ".join(f"PI@b={b:<5}" for b in BETAS) + "  frac f<1", flush=True)
    trial_times = []
    for eta in ETAS:
        m = with_params(mcfg, eta=eta)
        t = time.perf_counter()
        res = run_protocol(ProtocolRequest("appetitive", CS_PLUS), weights, m, {}, simulate, base_settings)
        trial_times.append((time.perf_counter() - t) / 6)  # includes test, upper bound
        f = res["updated"].factors
        tw = effective_weights(weights, [res["updated"]], m)
        d = _test_drive(CS_PLUS, tw, m, simulate, base_settings, SEED)
        pis = [tmaze.preference(d, air_drive, b, SEED)["pi"] for b in BETAS]
        print(f"{eta:<6} {d.mean():9.2f} {d.mean() - naive_cs.mean():+7.2f}   "
              + " ".join(f"{p:+10.2f}" for p in pis) + f"  {np.mean(f < 1):.3f}", flush=True)

    # 4. Naive |PI| vs beta --------------------------------------------------------
    print("\n== 4. Naive PI over 5 word pairs (A at seed, B at seed+1) ==", flush=True)
    print("pair            dA mean  dB mean  diff   " + " ".join(f"PI@b={b:<5}" for b in BETAS), flush=True)
    for a, b in NAIVE_PAIRS:
        da = _test_drive(a, weights, mcfg, simulate, base_settings, SEED)
        db = _test_drive(b, weights, mcfg, simulate, base_settings, SEED + 1)
        pis = [tmaze.preference(da, db, beta, SEED)["pi"] for beta in BETAS]
        print(f"{a + '/' + b:<15} {da.mean():8.2f} {db.mean():8.2f} {da.mean() - db.mean():+6.2f}  "
              + " ".join(f"{p:+10.2f}" for p in pis), flush=True)

    # 5. Trial time --------------------------------------------------------------
    print("\n== 5. Wall time per training trial ==", flush=True)
    opto = {**odor, **{int(r): float(mcfg.params["dan_rate_hz"]) for r in mcfg.pam_rows}}
    t = time.perf_counter()
    simulate(weights, opto, one)
    print(f"one pairing trial: {time.perf_counter() - t:.2f} s; "
          f"protocol avg per trial incl. test: {np.mean(trial_times):.2f} s", flush=True)
    print(f"\ntotal {time.perf_counter() - t0:.0f} s", flush=True)


# --- memory-centre circuit (spec §14) ---------------------------------------------
MB_ODOR_RATES = [300, 350, 400, 450, 500]
MB_BG_RATES = [5, 8, 10, 12, 15, 20]
MB_BETAS = [0.03, 0.1, 0.3, 1.0, 3.0]
MB_ETAS = [0.1, 0.3, 0.5, 0.8, 1.0]
CS_MINUS = "apple"  # shares no glomerulus with "treat" (asserted)
ROBUST_BG = [0, 10, 40]  # appetitive direction at other backgrounds


def _capture(mcfg, store):
    """simulate wrapper keeping the T-maze drive of every multi-fly arm (CS+, CS-, air)."""
    def sim(w, inputs, settings):
        out = simulate(w, inputs, settings)
        if settings.trials > 1:
            store.append(tmaze.drive(out.trial_hz, mcfg))
        return out
    return sim


def _epi_row(da, db, betas):
    return " ".join(f"{tmaze.expected_pi(da, db, b):+8.3f}" for b in betas)


def main_mb() -> None:
    t0 = time.perf_counter()
    full = load_weights(WEIGHTS, INDEX)
    W = build_mb_circuit(full, MEMORY)
    mcfg = load_memory_config(MEMORY, W, receptor_types=full.cell_types)
    lo_hz, hi_hz = mcfg.params["mbon_spontaneous_target_hz"]
    settings = SimSettings(seed=SEED, deadline_s=3600.0)
    one = dataclasses.replace(settings, trials=1, sim_ms=float(mcfg.params["trial_ms"]))
    ten = dataclasses.replace(settings, trials=10)
    thr = mcfg.params["kc_threshold_hz"]
    pn_rows = [i for i, t in enumerate(W.cell_types) if t and "PN" in t]
    print(f"MB circuit: {W.matrix.shape[0]} neurons ({len(pn_rows)} PNs), {W.matrix.nnz} connections, "
          f"|syn| {abs(W.matrix).sum():.0f}; pool {len(mcfg.glomeruli)}; KC->MBON synapses "
          f"{len(mcfg.syn_pos)}; seed {SEED}; built in {time.perf_counter() - t0:.1f} s", flush=True)
    for w in mcfg.warnings:
        if "glomerulus" in w:
            print("warning:", w)
    assert not set(odor_code(CS_PLUS, mcfg.glomeruli)) & set(odor_code(CS_MINUS, mcfg.glomeruli))

    # 1. odor_rate_hz ---------------------------------------------------------------
    print(f"\n== 1. KC active fraction (>= {thr:g} Hz), 1 trial, no MBON background ==", flush=True)
    print("word      code                        " + " ".join(f"{r:>7}Hz" for r in MB_ODOR_RATES), flush=True)
    frac = {}
    for word in KC_WORDS:
        row = []
        for r in MB_ODOR_RATES:
            out = simulate(W, odor_inputs(word, mcfg, r), one)
            frac[(word, r)] = out.mean_hz[mcfg.kc_rows] >= thr
            row.append(f"{frac[(word, r)].mean():9.4f}")
        print(f"{word:<9} {str(odor_code(word, mcfg.glomeruli)):<27} " + " ".join(row), flush=True)
    ok = [r for r in MB_ODOR_RATES if all(0.05 <= frac[(w, r)].mean() <= 0.10 for w in KC_WORDS)]
    if not ok:
        print("STOP: no odor rate gives 5-10% for all 5 words", flush=True)
        return
    odor_hz = ok[0]
    print(f"chosen odor_rate_hz = {odor_hz} (lowest with all 5 words in [0.05, 0.10]; passing: {ok})", flush=True)
    jac = []
    for i, a in enumerate(KC_WORDS):
        for b in KC_WORDS[i + 1:]:
            x, y = frac[(a, odor_hz)], frac[(b, odor_hz)]
            jac.append(np.sum(x & y) / max(1, np.sum(x | y)))
    print(f"Jaccard of active KC sets at {odor_hz} Hz: {min(jac):.3f}-{max(jac):.3f}", flush=True)

    # 2. mbon_background_hz ---------------------------------------------------------
    print(f"\n== 2. Naive MBON rate, no odor, 10 flies; target {lo_hz}-{hi_hz} Hz ==", flush=True)
    bg_mean = {}
    for bg in MB_BG_RATES:
        mb = with_params(mcfg, mbon_background_hz=float(bg))
        out = simulate(W, background(mb), ten)
        r = out.mean_hz[mcfg.mbon_rows]
        bg_mean[bg] = r.mean()
        print(f"bg {bg:>4} Hz: MBON mean {r.mean():6.2f} (median {np.median(r):6.2f}, min {r.min():5.2f}, "
              f"max {r.max():6.2f}); approach {r[mcfg.mbon_sign == 1].mean():6.2f} avoid "
              f"{r[mcfg.mbon_sign == -1].mean():6.2f}; KC {np.mean(out.mean_hz[mcfg.kc_rows] >= thr):.4f}", flush=True)
    inside = [b for b in MB_BG_RATES if lo_hz <= bg_mean[b] <= hi_hz]
    if not inside:
        print("STOP: no background in range", flush=True)
        return
    mid = 0.5 * (lo_hz + hi_hz)
    bg_hz = min(inside, key=lambda b: abs(bg_mean[b] - mid))
    print(f"chosen mbon_background_hz = {bg_hz} (inside range: {inside}; closest to {mid:g} Hz)", flush=True)
    m = with_params(mcfg, odor_rate_hz=float(odor_hz), mbon_background_hz=float(bg_hz))
    fr = [np.mean(simulate(W, _merge(background(m), odor_inputs(w, m)), one).mean_hz[m.kc_rows] >= thr)
          for w in KC_WORDS]
    print(f"KC fraction re-check with background: {' '.join(f'{x:.4f}' for x in fr)}", flush=True)

    # per-MBON-type table (explains the drive) --------------------------------------
    print("\n== MBON types: sign, cells, KC->MBON synapses per cell, air / odor rate (mean of 5 words, "
          "10 flies), compartment dopamine d under all-PAM / all-PPL1 at dan_rate_hz ==", flush=True)
    air = simulate(W, background(m), ten).mean_hz
    ev = np.mean([simulate(W, _merge(background(m), odor_inputs(w, m)), ten).mean_hz for w in KC_WORDS], axis=0)
    N = W.matrix.shape[0]

    def dop(rows):
        r = np.zeros(N)
        r[rows] = m.params["dan_rate_hz"]
        return {j: float(np.clip((np.asarray(w, float) * r[d]).sum() / np.sum(w) / m.params["dan_ref_hz"], 0, 1))
                for j, (d, w) in m.mbon_dans.items()}
    dp, dq = dop(m.pam_rows), dop(m.ppl1_rows)
    kc_in = np.asarray(W.matrix[m.kc_rows].sum(axis=0)).ravel()
    by = {}
    for k, j in enumerate(m.mbon_rows):
        by.setdefault(W.cell_types[j], []).append((int(m.mbon_sign[k]), int(j)))
    print("type         sign  n   KCsyn    air    odor   delta  dPAM dPPL1", flush=True)
    for t in sorted(by):
        js = [j for _, j in by[t]]
        print(f"{t:<12} {by[t][0][0]:+d}  {len(js):>2} {kc_in[js].mean():7.0f} {air[js].mean():6.2f} {ev[js].mean():7.2f} "
              f"{ev[js].mean() - air[js].mean():+7.2f}  {np.mean([dp.get(j, 0) for j in js]):.2f}  "
              f"{np.mean([dq.get(j, 0) for j in js]):.2f}", flush=True)

    # 3. beta: naive pairs ----------------------------------------------------------
    print(f"\n== 3. Naive expected PI, {m.params['test_trials']} flies/arm (A seed, B seed+1) ==", flush=True)
    print("pair            dA mean  dB mean   diff  " + " ".join(f"b={b:<6}" for b in MB_BETAS), flush=True)
    naive = {}
    for a, b in NAIVE_PAIRS:
        da = _test_drive(a, W, m, simulate, settings, SEED)
        db = _test_drive(b, W, m, simulate, settings, SEED + 1)
        naive[(a, b)] = (da, db)
        print(f"{a + '/' + b:<15} {da.mean():8.2f} {db.mean():8.2f} {da.mean() - db.mean():+6.2f}  "
              + _epi_row(da, db, MB_BETAS), flush=True)
    passing = [b for b in MB_BETAS if all(abs(tmaze.expected_pi(da, db, b)) < 0.15 for da, db in naive.values())]
    print(f"betas with all 5 naive |expected PI| < 0.15: {passing}", flush=True)

    # 4. eta: appetitive, aversive, extinction, specificity -------------------------
    print(f"\n== 4. Training: CS+ '{CS_PLUS}' vs CS- '{CS_MINUS}', 6 pairings (+6 extinction) ==", flush=True)
    print("expected PI columns: beta = " + " ".join(f"{b:<8}" for b in MB_BETAS), flush=True)
    for eta in MB_ETAS:
        me = with_params(m, eta=eta)
        res = {}
        for preset in ("appetitive", "aversive", "extinction"):
            cap: list = []
            t = time.perf_counter()
            out = run_protocol(ProtocolRequest(preset, CS_PLUS, CS_MINUS), W, me, {}, _capture(me, cap), settings)
            res[preset] = (cap, out)
            f = out["updated"].factors
            print(f"eta {eta:<4} {preset:<10} CS+ {cap[0].mean():6.2f} CS- {cap[1].mean():6.2f} air {cap[2].mean():6.2f} "
                  f"| vs CS-: {_epi_row(cap[0], cap[1], MB_BETAS)} | vs air: {_epi_row(cap[0], cap[2], MB_BETAS)} "
                  f"| depressed {np.mean(f < 1):.4f} ({time.perf_counter() - t:.0f} s)", flush=True)
        upd = res["appetitive"][1]["updated"]
        tw = effective_weights(W, [upd], me)
        d0 = _test_drive(CS_MINUS, W, me, simulate, settings, SEED)
        d1 = _test_drive(CS_MINUS, tw, me, simulate, settings, SEED)
        air_d = res["appetitive"][0][2]
        print(f"eta {eta:<4} specificity '{CS_MINUS}' vs air, change in expected PI: "
              + " ".join(f"{tmaze.expected_pi(d1, air_d, b) - tmaze.expected_pi(d0, air_d, b):+8.3f}"
                         for b in MB_BETAS), flush=True)

    # robustness: appetitive direction at other backgrounds (eta 0.5) ---------------
    print("\n== Robustness: appetitive CS+ drive change at other backgrounds (eta 0.5) ==", flush=True)
    for bg in ROBUST_BG:
        mb = with_params(m, mbon_background_hz=float(bg), eta=0.5)
        cap = []
        run_protocol(ProtocolRequest("appetitive", CS_PLUS, CS_MINUS), W, mb, {}, _capture(mb, cap), settings)
        d_naive = _test_drive(CS_PLUS, W, mb, simulate, settings, SEED)
        print(f"bg {bg:>3}: CS+ drive naive {d_naive.mean():6.2f} -> trained {cap[0].mean():6.2f} "
              f"({cap[0].mean() - d_naive.mean():+.2f}); vs CS- expected PI {_epi_row(cap[0], cap[1], MB_BETAS)}",
              flush=True)

    # 5. trial time -----------------------------------------------------------------
    opto = _merge(background(m), odor_inputs(CS_PLUS, m), {int(r): m.params["dan_rate_hz"] for r in m.pam_rows})
    t = time.perf_counter()
    simulate(W, opto, one)
    print(f"\none pairing trial: {time.perf_counter() - t:.2f} s", flush=True)
    print(f"total {time.perf_counter() - t0:.0f} s", flush=True)


# --- rate model (spec §16), naive flies only ----------------------------------------
# Pre-registered order (task R2 brief): theta/g_APL, b_hz, w0, noise_sd (fixed), beta.
# No training call (run_protocol, learn, extinguish) is made in this mode.
RATE_G = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
RATE_THETA = [round(0.005 * i, 3) for i in range(0, 161)]  # 0 .. 0.8 (theta >= 0)
RATE_NOISE_SD = 0.1
RATE_B_TARGET_HZ = 12.0
KC_LO, KC_HI = 0.05, 0.10


def main_rate() -> None:
    from flybrain.protocol import test_preference
    from flybrain.rate_mb import kc_fixed_point, load_rate_params, rate_base, rate_simulator

    t0 = time.perf_counter()
    full = load_weights(WEIGHTS, INDEX)
    W = build_mb_circuit(full, MEMORY)
    mcfg = load_memory_config(MEMORY, W, receptor_types=full.cell_types)
    rp0 = dataclasses.replace(load_rate_params(MEMORY), noise_sd=RATE_NOISE_SD)
    settings = SimSettings(seed=SEED, deadline_s=3600.0)
    one = dataclasses.replace(settings, trials=1, sim_ms=float(mcfg.params["trial_ms"]))
    thr = mcfg.params["kc_threshold_hz"]
    print(f"rate model, MB circuit {W.matrix.shape[0]} neurons; KCs {len(mcfg.kc_rows)}; MBONs "
          f"{len(mcfg.mbon_rows)}; KC->MBON synapses {len(mcfg.syn_pos)}; seed {SEED}; noise_sd "
          f"{RATE_NOISE_SD}; KC active = mean KC Hz >= {thr:g} (r >= {thr / rp0.kc_scale_hz:g}); "
          f"loaded in {time.perf_counter() - t0:.1f} s", flush=True)

    def inputs(word):
        return _merge(background(mcfg), {} if word is None else odor_inputs(word, mcfg))

    # 1. theta, g_APL -------------------------------------------------------------------
    # h per word, exactly as the gate's KC check draws it (1 trial, seed 0): with theta 0
    # and g 0 the simulator returns r_KC = h, so KC Hz / kc_scale_hz = h.
    raw = rate_simulator(mcfg, dataclasses.replace(rp0, theta=0.0, g_apl=0.0))
    Wb = rate_base(W, mcfg, rp0.w0)
    h = {w: raw(Wb, inputs(w), one).trial_hz[mcfg.kc_rows, 0].astype(np.float64) / rp0.kc_scale_hz
         for w in KC_WORDS}
    for w in KC_WORDS:
        print(f"h[{w}]: KCs with h > 0 {np.mean(h[w] > 0):.4f}; max {h[w].max():.3f}; "
              f"p90/p95/p99 of h>0: {np.percentile(h[w][h[w] > 0], [90, 95, 99]).round(3)}", flush=True)

    def fracs(theta, g):
        rp = dataclasses.replace(rp0, theta=theta, g_apl=g)
        return [float(np.mean(kc_fixed_point(h[w][None, :], rp)[0] * rp.kc_scale_hz >= thr)) for w in KC_WORDS]

    print(f"\n== 1. theta x g_APL: KC active fraction, 5 words; passing = all in [{KC_LO}, {KC_HI}] ==",
          flush=True)
    chosen = None
    for g in RATE_G:
        passing = []
        for th in RATE_THETA:
            f = fracs(th, g)
            if all(KC_LO <= x <= KC_HI for x in f):
                passing.append((th, f))
        if passing:
            lo_t, hi_t = passing[0][0], passing[-1][0]
            print(f"g_APL {g:<5}: passing theta {lo_t:.3f}-{hi_t:.3f} ({len(passing)} grid values)", flush=True)
            for th, f in passing:
                print(f"    theta {th:.3f}: " + " ".join(f"{x:.4f}" for x in f), flush=True)
            if chosen is None:
                # within the lowest passing g_APL: theta minimising the worst distance to 7.5%
                th, f = min(passing, key=lambda p: max(abs(x - 0.075) for x in p[1]))
                chosen = (th, g, f)
        else:
            near = min(RATE_THETA, key=lambda t: sum(max(0, KC_LO - x) + max(0, x - KC_HI) for x in fracs(t, g)))
            print(f"g_APL {g:<5}: no theta passes; closest theta {near:.3f}: "
                  + " ".join(f"{x:.4f}" for x in fracs(near, g)), flush=True)
    if chosen is None:
        print("STOP: no (theta, g_APL) gives 5-10% active KCs for all 5 words", flush=True)
        return
    theta, g_apl, f = chosen
    print(f"chosen g_APL = {g_apl} (lowest passing), theta = {theta:.3f} (min worst |f - 0.075|): "
          + " ".join(f"{x:.4f}" for x in f), flush=True)
    rp = dataclasses.replace(rp0, theta=theta, g_apl=g_apl, b_hz=RATE_B_TARGET_HZ)
    sim = rate_simulator(mcfg, rp)
    check = [float(np.mean(sim(Wb, inputs(w), one).mean_hz[mcfg.kc_rows] >= thr)) for w in KC_WORDS]
    print(f"re-check through rate_simulator (gate's draw): " + " ".join(f"{x:.4f}" for x in check), flush=True)
    act = {w: sim(Wb, inputs(w), one).mean_hz[mcfg.kc_rows] >= thr for w in KC_WORDS}
    jac = [np.sum(act[a] & act[b]) / max(1, np.sum(act[a] | act[b]))
           for i, a in enumerate(KC_WORDS) for b in KC_WORDS[i + 1:]]
    print(f"Jaccard of active KC sets: {min(jac):.3f}-{max(jac):.3f}", flush=True)

    # 2. b_hz -----------------------------------------------------------------------------
    print(f"\n== 2. b_hz: naive MBON mean, no odor, {mcfg.params['test_trials']} flies ==", flush=True)
    flies = dataclasses.replace(settings, trials=int(mcfg.params["test_trials"]), sim_ms=float(mcfg.params["trial_ms"]))
    air = sim(Wb, inputs(None), flies)
    print(f"b_hz {rp.b_hz}: MBON mean {air.mean_hz[mcfg.mbon_rows].mean():.3f} Hz (min "
          f"{air.mean_hz[mcfg.mbon_rows].min():.3f}, max {air.mean_hz[mcfg.mbon_rows].max():.3f}); "
          f"KC active with no odor {np.mean(air.mean_hz[mcfg.kc_rows] >= thr):.4f}", flush=True)
    b0 = float(air.mean_hz[mcfg.mbon_rows].mean())

    # 3. w0 -------------------------------------------------------------------------------
    # The odor-evoked MBON increase is linear in w0 (all terms >= 0, so the max(0, .) never
    # binds): measure it at w0 = 1, then sweep a grid around 50%.
    unit = np.mean([sim(rate_base(W, mcfg, 1.0), inputs(w), flies).mean_hz[mcfg.mbon_rows].mean() - b0
                    for w in KC_WORDS])
    w_star = 0.5 * b0 / unit
    print(f"\n== 3. w0: mean MBON rise over b (all MBON rows, mean of 5 words, {flies.trials} flies, seed 0) ==",
          flush=True)
    print(f"rise at w0 = 1: {unit:.4f} Hz; 50% at w0 = {w_star:.4f}", flush=True)
    grid = sorted({float(f"{w_star * k:.3g}") for k in (0.8, 0.9, 1.0, 1.1, 1.2)} | {float(f"{w_star:.3g}")})
    rises = {}
    for w0 in grid:
        Wt = rate_base(W, mcfg, w0)
        per = [sim(Wt, inputs(w), flies).mean_hz[mcfg.mbon_rows].mean() / b0 - 1 for w in KC_WORDS]
        rises[w0] = float(np.mean(per))
        print(f"w0 {w0:<8g}: rise {100 * rises[w0]:6.2f}% (per word " + " ".join(f"{100 * x:.1f}" for x in per)
              + ")", flush=True)
    inside = [w for w in grid if 0.40 <= rises[w] <= 0.60]
    w0 = min(inside, key=lambda w: abs(rises[w] - 0.5))
    print(f"chosen w0 = {w0:g} (rise {100 * rises[w0]:.2f}%, nearest 50%)", flush=True)
    rp = dataclasses.replace(rp, w0=w0)
    sim = rate_simulator(mcfg, rp)
    Wb = rate_base(W, mcfg, w0)

    # 4. noise_sd fixed ---------------------------------------------------------------------
    print(f"\n== 4. noise_sd = {rp.noise_sd} (fixed, spec §16) ==", flush=True)

    # 5. beta -------------------------------------------------------------------------------
    print("\n== 5. beta: naive expected PI on the gate's 5 pairs (test_preference, arm_seeds on seed 0) ==",
          flush=True)
    drives = {}

    def keep(w, inp, s):
        out = sim(w, inp, s)
        drives.setdefault("cur", []).append(tmaze.drive(out.trial_hz, mcfg))
        return out

    for a, b in NAIVE_PAIRS:
        drives["cur"] = []
        res = test_preference(a, b, Wb, mcfg, {}, keep, settings)
        da, db = drives["cur"]
        drives[(a, b)] = (da, db)
        print(f"{a + '/' + b:<12} V_A {da.mean():9.3f} V_B {db.mean():9.3f} dV {da.mean() - db.mean():+8.3f} "
              f"(sd {np.std(da - db, ddof=1):.3f}); expected PI at params.beta {res['expected_pi']:+.4f}", flush=True)
    pairs = [drives[p] for p in NAIVE_PAIRS]

    def worst(beta):
        return max(abs(tmaze.expected_pi(da, db, beta)) for da, db in pairs)

    betas = np.logspace(-4, 2, 601)
    ok = [b for b in betas if worst(b) < 0.15]
    print("beta     worst naive |expected PI|", flush=True)
    for b in (1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        print(f"{b:<8g} {worst(b):.4f}", flush=True)
    if not ok:
        print("STOP: no beta passes", flush=True)
        return
    # refine above the largest passing grid value, then round down to 3 significant figures
    lo = max(ok)
    hi = lo * 10 ** 0.01
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if worst(mid) < 0.15 else (lo, mid)
    e = int(np.floor(np.log10(lo))) - 2
    beta = np.floor(lo / 10 ** e) * 10 ** e
    beta = float(f"{beta:.3g}")
    monotone = all(worst(b) < 0.15 for b in betas if b <= beta)
    print(f"largest passing beta {lo:.6g} -> beta = {beta:g} (3 s.f., rounded down); all smaller grid betas "
          f"pass: {monotone}", flush=True)
    for (a, b), (da, db) in zip(NAIVE_PAIRS, pairs):
        print(f"  {a + '/' + b:<12} expected PI {tmaze.expected_pi(da, db, beta):+.4f}", flush=True)
    print(f"\nRESULT rate: theta {theta} g_apl {g_apl} b_hz {rp.b_hz} w0 {w0:g} noise_sd {rp.noise_sd}; "
          f"params.beta {beta:g}; total {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    main_rate() if "--rate" in args else main_mb() if "--mb" in args else main()
