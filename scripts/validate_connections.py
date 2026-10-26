
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CONNECTIONS_FILE = RAW_DIR / "connections_princeton.csv.gz"
CELL_TYPES_FILE = RAW_DIR / "consolidated_cell_types.csv.gz"

CHUNK_SIZE = 250_000

if not CONNECTIONS_FILE.is_file():
    raise FileNotFoundError(CONNECTIONS_FILE)

if not CELL_TYPES_FILE.is_file():
    raise FileNotFoundError(CELL_TYPES_FILE)

# Load neuron IDs from the much smaller annotation table.
cell_types = pd.read_csv(
    CELL_TYPES_FILE,
    usecols=["root_id"],
)

known_ids = set(cell_types["root_id"].dropna().astype("int64"))

total_rows = 0
missing_values = 0
self_loops = 0
invalid_syn_counts = 0

min_syn_count = None
max_syn_count = None

pre_ids = set()
post_ids = set()
unknown_endpoint_ids = set()

neuropils = set()
nt_types = set()

columns = [
    "pre_root_id",
    "post_root_id",
    "neuropil",
    "syn_count",
    "nt_type",
]

for chunk in pd.read_csv(
    CONNECTIONS_FILE,
    usecols=columns,
    chunksize=CHUNK_SIZE,
):
    total_rows += len(chunk)

    missing_values += int(chunk.isna().sum().sum())

    self_loops += int(
        (chunk["pre_root_id"] == chunk["post_root_id"]).sum()
    )

    invalid_syn_counts += int(
        (chunk["syn_count"] <= 0).sum()
    )

    chunk_min = int(chunk["syn_count"].min())
    chunk_max = int(chunk["syn_count"].max())

    min_syn_count = (
        chunk_min if min_syn_count is None
        else min(min_syn_count, chunk_min)
    )
    max_syn_count = (
        chunk_max if max_syn_count is None
        else max(max_syn_count, chunk_max)
    )

    pre_ids.update(chunk["pre_root_id"].dropna().astype("int64"))
    post_ids.update(chunk["post_root_id"].dropna().astype("int64"))

    endpoints = set(pre_ids) | set(post_ids)
    # Check this chunk's endpoints against the annotation IDs.
    chunk_endpoints = (
        set(chunk["pre_root_id"].dropna().astype("int64"))
        | set(chunk["post_root_id"].dropna().astype("int64"))
    )
    unknown_endpoint_ids.update(chunk_endpoints - known_ids)

    neuropils.update(chunk["neuropil"].dropna().unique())
    nt_types.update(chunk["nt_type"].dropna().unique())

print("=== Full connection dataset validation ===")
print(f"Rows scanned: {total_rows:,}")
print(f"Missing values: {missing_values:,}")
print(f"Self-loop rows: {self_loops:,}")
print(f"Non-positive syn_count rows: {invalid_syn_counts:,}")
print(f"Minimum syn_count: {min_syn_count}")
print(f"Maximum syn_count: {max_syn_count}")

print("\n=== Graph coverage ===")
print(f"Unique presynaptic IDs: {len(pre_ids):,}")
print(f"Unique postsynaptic IDs: {len(post_ids):,}")
print(f"Unique endpoint IDs: {len(pre_ids | post_ids):,}")
print(f"Annotation IDs: {len(known_ids):,}")
print(f"Endpoint IDs absent from annotation table: "
      f"{len(unknown_endpoint_ids):,}")

print("\n=== Categories ===")
print(f"Neuropils ({len(neuropils)}): {sorted(neuropils)}")
print(f"Predicted NT types ({len(nt_types)}): {sorted(nt_types)}")

print("\nValidation scan complete.")
