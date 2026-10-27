from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, load_npz, save_npz

from flybrain.models import Weights

# Shiu et al. (philshiu/Drosophila_brain_model, model.py) ships precomputed signs in
# Connectivity_783.parquet and has no nt_type mapping; GABA/GLUT inhibitory is the brief's default.
NT_SIGN = {"GABA": -1, "GLUT": -1}


def build_weights(connections: pd.DataFrame, cell_types: pd.DataFrame) -> Weights:
    sign = connections["nt_type"].map(NT_SIGN).fillna(1).astype(np.int64)
    df = pd.DataFrame(
        {
            "pre": connections["pre_root_id"].to_numpy(),
            "post": connections["post_root_id"].to_numpy(),
            "signed": connections["syn_count"].to_numpy() * sign.to_numpy(),
            "sign": sign.to_numpy(),
        }
    )
    root_ids = np.union1d(df["pre"].unique(), df["post"].unique()).astype(np.int64)
    df["pre"] = np.searchsorted(root_ids, df["pre"].to_numpy())
    df["post"] = np.searchsorted(root_ids, df["post"].to_numpy())

    # Mixed-sign pairs (records with different nt_types) get the summed signed value.
    grouped = df.groupby(["pre", "post"], sort=True).agg(
        signed=("signed", "sum"), nsign=("sign", "nunique")
    )
    print(f"mixed-sign pairs: {int((grouped['nsign'] > 1).sum())}")

    n = len(root_ids)
    pre = grouped.index.get_level_values("pre").to_numpy()
    post = grouped.index.get_level_values("post").to_numpy()
    # coo->csr keeps explicit zeros (pairs whose signed sum cancels), so nnz == directed edges.
    matrix = coo_matrix(
        (grouped["signed"].to_numpy().astype(np.float32), (pre, post)), shape=(n, n)
    ).tocsr()

    type_of = dict(zip(cell_types["root_id"], cell_types["primary_type"]))
    types = [
        t if isinstance(t, str) else None for t in (type_of.get(int(r)) for r in root_ids)
    ]
    return Weights(
        matrix=matrix,
        root_ids=root_ids,
        cell_types=types,
        index_of={int(r): i for i, r in enumerate(root_ids)},
    )


def save_weights(w: Weights, npz_path: Path, index_path: Path) -> None:
    save_npz(npz_path, w.matrix)
    pd.DataFrame({"root_id": w.root_ids, "primary_type": w.cell_types}).to_parquet(index_path)


def load_weights(npz_path: Path, index_path: Path) -> Weights:
    matrix = load_npz(npz_path).tocsr()
    idx = pd.read_parquet(index_path)
    root_ids = idx["root_id"].to_numpy(dtype=np.int64)
    types = [t if isinstance(t, str) else None for t in idx["primary_type"]]
    return Weights(
        matrix=matrix,
        root_ids=root_ids,
        cell_types=types,
        index_of={int(r): i for i, r in enumerate(root_ids)},
    )
