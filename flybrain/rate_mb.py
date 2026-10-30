"""Connectome-wired firing-rate model of the memory centre (spec §16, option 2, choice A).

Replaces the spiking simulation for Lab runs only. `rate_simulator(mcfg, rp)` returns
`simulate(weights, inputs, settings) -> FiringRates`, the same signature as
`brain.simulate`, so protocol / plasticity / memory / T-maze code is reused unchanged.

Per fly (trial) t, steady state, dimensionless rates:
  PN   r_PN  = max(0, 1 + xi_t) on PN rows with any input > 0, else 0;
             xi ~ N(0, noise_sd), drawn from default_rng(settings.seed), one per trial per PN.
             Input magnitude is ignored (odor_rate_hz is a spiking-only parameter).
  KC   h     = W_PN->KC^T r_PN, W = positive PN->KC synapse counts, each KC column divided
             by that KC's total PN input count (columns sum to 1; no PN input -> h = 0).
       r_KC  = max(0, h - theta - g_APL * mean(r_KC)), solved exactly per trial by bisection
             on m = mean(r_KC) (ruling R2, see kc_fixed_point); RuntimeError after max_iter.
  MBON r_MBON_hz = max(0, b_hz + sum_k w_kj * r_KC_k), w = weights.matrix.data[mcfg.syn_pos]
             (so memory factors from effective_weights apply); w is in Hz per unit r_KC.
             MBON-row inputs (mbon_background_hz) are ignored.
Reported in Hz: PN r_PN * 100, KC r_KC * kc_scale_hz, MBON r_MBON_hz, APL (informational)
g_APL * mean(r_KC) * kc_scale_hz, PAM/PPL1 rows their input rates, every other row 0.
No other matrix entry drives anything (APL rows' own connections included).
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml
from scipy.sparse import csr_matrix, diags

from flybrain.models import FiringRates, SimSettings, Weights

DEFAULT_MEMORY_YAML = Path(__file__).resolve().parents[1] / "config" / "memory.yaml"
PN_HZ = 100.0  # reported PN rate per unit r_PN

# key -> (kind, check, description)
_SPECS = {
    "theta": (float, lambda v: True, "a number"),
    "g_apl": (float, lambda v: v >= 0, ">= 0"),
    "b_hz": (float, lambda v: v >= 0, ">= 0"),
    "w0": (float, lambda v: v > 0, "> 0"),
    "noise_sd": (float, lambda v: v >= 0, ">= 0"),
    "max_iter": (int, lambda v: v >= 1, ">= 1"),
    "tol": (float, lambda v: v > 0, "> 0"),
    "kc_scale_hz": (float, lambda v: v > 0, "> 0"),
}


@dataclass
class RateParams:
    theta: float
    g_apl: float
    b_hz: float
    w0: float
    noise_sd: float
    max_iter: int
    tol: float
    kc_scale_hz: float = 10.0
    pn_pattern: str = "PN"  # cell_types.pn in config/memory.yaml
    apl_pattern: str = "^APL$"  # cell_types.apl


def _number(value, kind, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"memory config '{name}' must be a number, got {value!r}")
    if kind is int:
        if float(value) != int(value):
            raise ValueError(f"memory config '{name}' must be an integer, got {value!r}")
        return int(value)
    return float(value)


def load_rate_params(path: Path) -> RateParams:
    """Read the `rate:` block (and the PN/APL cell-type patterns) of config/memory.yaml."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    block = raw.get("rate") if isinstance(raw, dict) else None
    if not isinstance(block, dict):
        raise ValueError("memory config is missing the 'rate' block")
    values = {}
    for key, (kind, ok, desc) in _SPECS.items():
        name = f"rate.{key}"
        if key not in block:
            if key == "kc_scale_hz":
                continue  # default 10 (ruling R1)
            raise ValueError(f"memory config is missing '{name}'")
        v = _number(block[key], kind, name)
        if not ok(v):
            raise ValueError(f"memory config '{name}' must be {desc}, got {v!r}")
        values[key] = v
    cell_types = raw.get("cell_types") or {}
    for key, field_name in (("pn", "pn_pattern"), ("apl", "apl_pattern")):
        if isinstance(cell_types.get(key), str):
            values[field_name] = cell_types[key]
    return RateParams(**values)


def rate_base(weights: Weights, mcfg, w0: float | None = None) -> Weights:
    """Copy of `weights` with every KC->MBON synapse (mcfg.syn_pos) set to w0 (choice A).

    w0 defaults to `rate.w0` of config/memory.yaml. Everything else is unchanged.
    """
    if w0 is None:
        w0 = load_rate_params(DEFAULT_MEMORY_YAML).w0
    m = weights.matrix.copy()
    m.data[mcfg.syn_pos] = w0
    return Weights(m, weights.root_ids, weights.cell_types, weights.index_of)


def _rows(types: list, pattern: str) -> np.ndarray:
    rx = re.compile(pattern)
    return np.array([i for i, t in enumerate(types) if t and rx.search(t)], dtype=np.int64)


def kc_fixed_point(h: np.ndarray, rp: RateParams) -> np.ndarray:
    """r = max(0, h - theta - g_APL * mean(r)) per row of h ([trials, n_kc]).

    Spec §16 equation, unchanged; only the solver differs (controller ruling R2). With
    m = mean(r) the fixed point reduces to the scalar m = F(m) := mean(max(0, h - theta - g*m)).
    F is non-increasing, so G(m) = F(m) - m is strictly decreasing with a unique root in
    [0, F(0)]. It is found by bisection per trial until |G| < tol (then |m - m*| <= |G|, since
    G' <= -1), within max_iter steps; RuntimeError on an invalid bracket or an exhausted cap.
    Unlike plain iteration, this converges for any g_APL >= 0.
    """
    h = np.asarray(h, dtype=np.float64)
    base = h - rp.theta

    def G(m):
        return np.maximum(0.0, base - rp.g_apl * m[:, None]).mean(axis=1) - m

    lo = np.zeros(h.shape[0])
    hi = G(lo)  # F(0)
    g_lo, g_hi = G(lo), G(hi)
    if not (np.all(np.isfinite(g_lo)) and np.all(g_lo >= -rp.tol) and np.all(g_hi <= rp.tol)):
        raise RuntimeError(f"KC rates did not converge: invalid bisection bracket "
                           f"(theta={rp.theta}, g_apl={rp.g_apl})")
    m_star = np.where(np.abs(g_lo) < rp.tol, lo, np.nan)
    m_star = np.where(np.isnan(m_star) & (np.abs(g_hi) < rp.tol), hi, m_star)
    for _ in range(rp.max_iter):
        todo = np.isnan(m_star)
        if not todo.any():
            break
        mid = 0.5 * (lo + hi)
        gm = G(mid)
        m_star = np.where(todo & (np.abs(gm) < rp.tol), mid, m_star)
        lo = np.where(gm > 0, mid, lo)
        hi = np.where(gm < 0, mid, hi)
    if np.isnan(m_star).any():
        raise RuntimeError(
            f"KC rates did not converge within max_iter={rp.max_iter} bisection steps "
            f"(theta={rp.theta}, g_apl={rp.g_apl}, tol={rp.tol})"
        )
    return np.maximum(0.0, base - rp.g_apl * m_star[:, None])


def rate_simulator(mcfg, rp: RateParams) -> Callable[[Weights, dict, SimSettings], FiringRates]:
    """`simulate(weights, inputs, settings)` for the rate model (see module docstring)."""
    kc = np.asarray(mcfg.kc_rows, dtype=np.int64)
    mbon = np.asarray(mcfg.mbon_rows, dtype=np.int64)
    dans = np.union1d(mcfg.pam_rows, mcfg.ppl1_rows).astype(np.int64)
    kc_idx = {int(r): i for i, r in enumerate(kc)}
    mbon_idx = {int(r): i for i, r in enumerate(mbon)}
    syn_kc = np.array([kc_idx[int(r)] for r in mcfg.syn_pre], dtype=np.int64)
    syn_mbon = np.array([mbon_idx[int(r)] for r in mcfg.syn_post], dtype=np.int64)
    other = np.union1d(np.union1d(kc, mbon), dans)

    def simulate(weights: Weights, inputs: dict, settings: SimSettings) -> FiringRates:
        m = weights.matrix.tocsr()
        n, trials = m.shape[0], int(settings.trials)
        types = weights.cell_types
        pn = np.setdiff1d(_rows(types, rp.pn_pattern), other)
        apl = np.setdiff1d(_rows(types, rp.apl_pattern), other)
        inp = {int(k): float(v) for k, v in inputs.items()}

        # PN -> KC, positive counts, each KC column normalised to sum 1
        w = m[pn][:, kc].maximum(0).tocsc()
        total = np.asarray(w.sum(axis=0)).ravel()
        scale = np.divide(1.0, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
        w_norm = (w @ diags(scale)).tocsr()

        rng = np.random.default_rng(settings.seed)
        xi = rng.normal(0.0, rp.noise_sd, size=(trials, pn.size))
        active = np.array([inp.get(int(r), 0.0) > 0 for r in pn], dtype=bool)
        r_pn = np.where(active, np.maximum(0.0, 1.0 + xi), 0.0)  # [trials, n_pn]

        h = np.asarray((w_norm.T @ r_pn.T).T)  # [trials, n_kc]
        r_kc = kc_fixed_point(h, rp)

        k2m = csr_matrix((np.asarray(m.data[mcfg.syn_pos], dtype=np.float64), (syn_kc, syn_mbon)),
                         shape=(kc.size, mbon.size))
        r_mbon = np.maximum(0.0, rp.b_hz + np.asarray((k2m.T @ r_kc.T).T))  # Hz

        trial = np.zeros((n, trials), dtype=np.float64)
        trial[pn] = r_pn.T * PN_HZ
        trial[kc] = r_kc.T * rp.kc_scale_hz
        trial[mbon] = r_mbon.T
        trial[apl] = rp.g_apl * r_kc.mean(axis=1) * rp.kc_scale_hz
        for d in dans:
            trial[d] = inp.get(int(d), 0.0)
        return FiringRates(trial.mean(axis=1), trial.std(axis=1), trial.astype(np.float32))

    return simulate
