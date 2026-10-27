import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from flybrain.weights import build_weights, save_weights  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

CONNECTIONS_FILE = RAW_DIR / "connections_princeton.csv.gz"
CELL_TYPES_FILE = RAW_DIR / "consolidated_cell_types.csv.gz"
WEIGHTS_FILE = OUTPUT_DIR / "brain_weights.npz"
INDEX_FILE = OUTPUT_DIR / "neuron_index.parquet"

for path in (CONNECTIONS_FILE, CELL_TYPES_FILE):
    if not path.is_file():
        raise FileNotFoundError(f"{path} (get it with scripts/download_codex.py, see docs/dataset.md)")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

connections = pd.read_csv(CONNECTIONS_FILE)
cell_types = pd.read_csv(CELL_TYPES_FILE, usecols=["root_id", "primary_type"])
w = build_weights(connections, cell_types)
save_weights(w, WEIGHTS_FILE, INDEX_FILE)

print(f"N: {len(w.root_ids):,}")
print(f"nnz: {w.matrix.nnz:,}")
print(f"abs total: {abs(w.matrix).sum():,.0f}")
