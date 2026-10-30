"""Calibrate the memory params (config/memory.yaml `params`) on the real connectome.

Prints (Task 5, spec §1 validation gate):
  1. KC active fraction for 5 fixed words across odor_rate_hz.
  2. DAN rates in optogenetic and natural modes.
  3. Appetitive PI (CS+ vs air) after 6 pairings across eta (and each beta).
  4. Naive |PI| over 5 fixed word pairs across beta.
  5. Wall time per training trial.

All runs use fixed seeds (SEED below), so the output is deterministic.

    .venv/Scripts/python scripts/calibrate_memory.py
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
from flybrain.protocol import ProtocolRequest, _test_drive, run_protocol  # noqa: E402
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


if __name__ == "__main__":
    main()
