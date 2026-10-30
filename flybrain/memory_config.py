"""Load config/memory.yaml and resolve it against the connectome.

Everything is resolved by `primary_type` in the neuron index; nothing is added to
the wiring. Synapse positions (`syn_pos`) index `weights.matrix.data`, so the
matrix must be canonical CSR (sorted indices, no duplicates). `brain.simulate`
calls `.tocsr()`, which returns a canonical CSR matrix unchanged, so the
positions stay valid for a copy of `.data` scaled at `syn_pos`.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import csr_matrix

from flybrain.models import Weights

# Sensory neuron types named after their antennal-lobe glomerulus. Only ORN_ types
# form the odor pool; HRN_/TRN_ names are accepted in exclusions (documentation).
POOL_PREFIX = "ORN_"
RECEPTOR_TYPE = re.compile(r"^(ORN|HRN|TRN)_(.+)$")
CELL_GROUPS = ("kc", "mbon", "pam", "ppl1")
VALENCE_RULES = ("aso_table", "dan_identity")
DAN_IDENTITY_MIN = 5  # P + Q below this -> sign 0 (spec §15.1)

# key -> (kind, check, description)
_POS = (lambda v: v > 0, "> 0")
PARAM_SPECS = {
    "odor_rate_hz": (float, *_POS),
    "kc_threshold_hz": (float, *_POS),
    "dan_rate_hz": (float, *_POS),
    "dan_ref_hz": (float, *_POS),
    "dan_min_hz": (float, lambda v: v >= 0, ">= 0"),
    "dan_min_synapses": (int, *_POS),
    "eta": (float, lambda v: 0 < v <= 1, "in (0, 1]"),
    "epsilon": (float, lambda v: 0 <= v <= 1, "in [0, 1]"),
    "floor": (float, lambda v: 0 < v < 1, "in (0, 1)"),
    "beta": (float, *_POS),
    "test_trials": (int, *_POS),
    "trial_ms": (float, *_POS),
    "mbon_background_hz": (float, lambda v: v >= 0, ">= 0"),
}


@dataclass
class MemoryConfig:
    glomeruli: list  # sorted pool after exclusions
    pn_rows: dict  # glomerulus -> np.ndarray of uniglomerular PN rows (odor input targets)
    kc_rows: np.ndarray
    mbon_rows: np.ndarray
    pam_rows: np.ndarray
    ppl1_rows: np.ndarray
    mbon_sign: np.ndarray  # aligned with mbon_rows: +1 approach, -1 avoid, 0 unknown
    syn_pos: np.ndarray  # indices into weights.matrix.data, KC->MBON with data > 0, CSR order
    syn_pre: np.ndarray  # KC row of each synapse
    syn_post: np.ndarray  # MBON row of each synapse
    syn_key: np.ndarray  # [S, 2] int64 (pre_root, post_root)
    mbon_dans: dict  # MBON row -> (DAN rows, synapse counts) with >= dan_min_synapses
    params: dict
    natural: dict  # {"reward": channel_id, "punishment": channel_id}
    warnings: list = field(default_factory=list)
    valence_rule: str = "aso_table"
    mbon_pq: np.ndarray | None = None  # [n_mbon, 2] direct (PAM, PPL1) synapse counts per MBON row


def dan_identity_sign(p: float, q: float) -> int:
    """Spec §15.1: PAM-dominated -> -1 (avoid), PPL1-dominated -> +1 (approach);
    P + Q < 5 or P == Q -> 0 (excluded)."""
    if p + q < DAN_IDENTITY_MIN or p == q:
        return 0
    return -1 if p > q else 1


def _require(node, key, where, kind=dict):
    name = f"{where}.{key}" if where else key
    if not isinstance(node, dict) or key not in node:
        raise ValueError(f"memory config is missing '{name}'")
    value = node[key]
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ValueError(f"memory config '{name}' must be a {kind.__name__}, got {value!r}")
    return value


def _number(value, kind, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"memory config '{name}' must be a number, got {value!r}")
    if kind is int:
        if float(value) != int(value):
            raise ValueError(f"memory config '{name}' must be an integer, got {value!r}")
        return int(value)
    return float(value)


def _params(raw: dict) -> dict:
    out = dict(raw)
    for key, (kind, ok, desc) in PARAM_SPECS.items():
        name = f"params.{key}"
        if key not in raw:
            raise ValueError(f"memory config is missing '{name}'")
        value = _number(raw[key], kind, name)
        if not ok(value):
            raise ValueError(f"memory config '{name}' must be {desc}, got {value!r}")
        out[key] = value
    return out


def _rows_matching(types: list, pattern: str, name: str) -> np.ndarray:
    try:
        rx = re.compile(pattern)
    except re.error as e:
        raise ValueError(f"memory config '{name}' is not a valid regex: {e}") from None
    rows = np.array([i for i, t in enumerate(types) if t and rx.search(t)], dtype=np.int64)
    if rows.size == 0:
        raise ValueError(f"memory config '{name}' ({pattern!r}) matches no neurons")
    return rows


def load_memory_config(path: Path, weights: Weights, receptor_types: list | None = None) -> MemoryConfig:
    """Resolve config/memory.yaml against `weights`.

    `receptor_types` are the cell types the glomerulus pool is built from (ORN_*
    types) and exclusions are checked against (ORN_/HRN_/TRN_ types). It defaults
    to `weights.cell_types`; pass the full neuron index's types when `weights` is
    the memory-centre circuit, which keeps no receptor neurons. A pool glomerulus
    with no uniglomerular PN in `weights` (pn_mapping) is dropped with a warning.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("memory config must be a mapping")
    warnings: list[str] = []
    types = weights.cell_types
    rtypes = types if receptor_types is None else receptor_types

    m = weights.matrix
    if not (isinstance(m, csr_matrix) and m.has_sorted_indices and m.has_canonical_format):
        raise ValueError("weights.matrix must be canonical CSR (sorted indices, no duplicates)")

    # --- glomerulus pool -------------------------------------------------------
    glom = _require(raw, "glomeruli", "")
    exclude = _require(glom, "exclude", "glomeruli", list)
    receptor_glomeruli = {mt.group(2) for t in rtypes if t and (mt := RECEPTOR_TYPE.match(t))}
    excluded = set()
    for i, entry in enumerate(exclude):
        where = f"glomeruli.exclude[{i}]"
        name = _require(entry, "name", where, str)
        reason = _require(entry, "reason", where, str)
        if not reason.strip():
            raise ValueError(f"memory config '{where}.reason' must not be empty")
        if name not in receptor_glomeruli:
            raise ValueError(
                f"memory config '{where}.name' {name!r} is not a glomerulus of any "
                "ORN_/HRN_/TRN_ type in the neuron index"
            )
        excluded.add(name)
    orn_glomeruli = {t[len(POOL_PREFIX):] for t in rtypes if t and t.startswith(POOL_PREFIX)}

    # --- uniglomerular PNs: odor input targets --------------------------------
    pn_map = _require(raw, "pn_mapping", "")
    pn_pattern = _require(pn_map, "pattern", "pn_mapping", str)
    aliases = pn_map.get("aliases") or {}
    if not isinstance(aliases, dict):
        raise ValueError("memory config 'pn_mapping.aliases' must be a mapping")
    try:
        pn_rx = re.compile(pn_pattern)
    except re.error as e:
        raise ValueError(f"memory config 'pn_mapping.pattern' is not a valid regex: {e}") from None
    pn_by: dict[str, list[int]] = {}
    for i, t in enumerate(types):
        if t and (mt := pn_rx.match(t)):
            pn_by.setdefault(mt.group(1), []).append(i)
    pn_rows = {}
    for g in sorted(orn_glomeruli - excluded):
        rows = pn_by.get(g) or pn_by.get(aliases.get(g, g))
        if rows:
            pn_rows[g] = np.array(rows, dtype=np.int64)
        else:
            warnings.append(f"glomerulus {g} has no uniglomerular PN (pn_mapping); dropped from the pool")
    glomeruli = sorted(pn_rows)
    if not glomeruli:
        raise ValueError("memory config 'glomeruli' leaves an empty pool")

    # --- cell groups -----------------------------------------------------------
    patterns = _require(raw, "cell_types", "")
    groups = {
        g: _rows_matching(types, _require(patterns, g, "cell_types", str), f"cell_types.{g}")
        for g in CELL_GROUPS
    }
    kc_rows, mbon_rows = groups["kc"], groups["mbon"]
    pam_rows, ppl1_rows = groups["pam"], groups["ppl1"]

    # --- MBON sign table -------------------------------------------------------
    sign_table = _require(raw, "mbon_sign", "")
    signs = {}
    for t, entry in sign_table.items():
        where = f"mbon_sign.{t}"
        s = _require(entry, "sign", where, int)
        if s not in (-1, 0, 1):
            raise ValueError(f"memory config '{where}.sign' must be -1, 0 or 1, got {s!r}")
        cit = _require(entry, "citation", where, str)
        if s != 0 and not cit.strip():
            raise ValueError(f"memory config '{where}.citation' must not be empty")
        signs[t] = s
    rule = raw.get("valence_rule", "aso_table")
    if rule not in VALENCE_RULES:
        raise ValueError(f"memory config 'valence_rule' must be one of {VALENCE_RULES}, got {rule!r}")
    # direct DAN -> MBON synapse counts (|signed count|), summed over all PAM / all PPL1
    pam_in = np.asarray(abs(m[pam_rows][:, mbon_rows]).sum(axis=0)).ravel()
    ppl1_in = np.asarray(abs(m[ppl1_rows][:, mbon_rows]).sum(axis=0)).ravel()
    mbon_pq = np.stack([pam_in, ppl1_in], axis=1).astype(np.float64)
    mbon_types = sorted({types[j] for j in mbon_rows})
    missing = [t for t in mbon_types if t not in signs]
    if missing:
        warnings.append(f"MBON types without a mbon_sign entry (sign 0): {', '.join(missing)}")
    extra = sorted(set(signs) - set(mbon_types))
    if extra:
        warnings.append(f"mbon_sign entries for types not in the index: {', '.join(extra)}")
    if rule == "aso_table":
        unknown = [t for t in mbon_types if signs.get(t, 0) == 0]
        if unknown:
            warnings.append(f"MBON types with unknown valence (sign 0, no drive): {', '.join(unknown)}")
        mbon_sign = np.array([signs.get(types[j], 0) for j in mbon_rows], dtype=np.int8)
    else:  # dan_identity: the table above is reference only
        mbon_sign = np.array([dan_identity_sign(p, q) for p, q in mbon_pq], dtype=np.int8)
        zero = sorted({types[j] for j, sg in zip(mbon_rows, mbon_sign) if sg == 0})
        if zero:
            warnings.append(f"MBON rows with sign 0 under dan_identity (P+Q<{DAN_IDENTITY_MIN} or P==Q), "
                            f"{int((mbon_sign == 0).sum())} rows, types: {', '.join(zero)}")

    # --- params / natural ------------------------------------------------------
    params = _params(_require(raw, "params", ""))
    nat = _require(raw, "natural", "")
    natural = {k: _require(nat, k, "natural", str) for k in ("reward", "punishment")}

    # --- KC -> MBON synapses (positions in CSR data) ---------------------------
    indptr = m.indptr.astype(np.int64)
    starts = indptr[kc_rows]
    lens = indptr[kc_rows + 1] - starts
    total = int(lens.sum())
    offs = np.cumsum(lens) - lens
    pos = np.repeat(starts - offs, lens) + np.arange(total, dtype=np.int64)
    pre = np.repeat(kc_rows, lens)
    is_mbon = np.zeros(m.shape[0], dtype=bool)
    is_mbon[mbon_rows] = True
    keep = is_mbon[m.indices[pos]] & (m.data[pos] > 0)
    syn_pos, syn_pre = pos[keep], pre[keep]
    syn_post = m.indices[syn_pos].astype(np.int64)
    root_ids = np.asarray(weights.root_ids, dtype=np.int64)
    syn_key = np.stack([root_ids[syn_pre], root_ids[syn_post]], axis=1).astype(np.int64)

    # --- DAN -> MBON (compartment defined by data) -----------------------------
    dan_rows = np.union1d(pam_rows, ppl1_rows)
    # synapse counts: |signed count| (dopamine is excitatory-signed, but be robust)
    sub = abs(m[dan_rows][:, mbon_rows]).tocsc()
    min_syn = params["dan_min_synapses"]
    mbon_dans = {}
    for k, j in enumerate(mbon_rows):
        lo, hi = sub.indptr[k], sub.indptr[k + 1]
        r, c = sub.indices[lo:hi], sub.data[lo:hi]
        ok = c >= min_syn
        if ok.any():
            order = np.argsort(r[ok])
            mbon_dans[int(j)] = (dan_rows[r[ok]][order].astype(np.int64), c[ok][order].astype(np.float32))
        else:
            warnings.append(
                f"MBON {types[j]} root {int(root_ids[j])} (row {int(j)}) has no PAM/PPL1 input "
                f"with >= {min_syn} synapses; it is never modified by dopamine"
            )

    return MemoryConfig(
        glomeruli=glomeruli,
        pn_rows=pn_rows,
        kc_rows=kc_rows,
        mbon_rows=mbon_rows,
        pam_rows=pam_rows,
        ppl1_rows=ppl1_rows,
        mbon_sign=mbon_sign,
        syn_pos=syn_pos,
        syn_pre=syn_pre,
        syn_post=syn_post,
        syn_key=syn_key,
        mbon_dans=mbon_dans,
        params=params,
        natural=natural,
        warnings=warnings,
        valence_rule=rule,
        mbon_pq=mbon_pq,
    )
