
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "connections_princeton.csv.gz"

if not DATA_FILE.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

print(f"File: {DATA_FILE.name}")
print(f"Compressed size: {DATA_FILE.stat().st_size / 1024**2:.2f} MiB")

# Read only a small sample first.
df = pd.read_csv(DATA_FILE, nrows=1_000)

print(f"\nColumns: {df.columns.tolist()}")
print(f"Sample rows: {len(df)}")

print("\nFirst 5 rows:")
print(df.head().to_string(index=False))

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values in sample:")
print(df.isna().sum().to_string())

expected = {
    "pre_root_id",
    "post_root_id",
    "neuropil",
    "syn_count",
    "nt_type",
}

missing_columns = expected - set(df.columns)
if missing_columns:
    raise ValueError(f"Unexpected schema; missing columns: {sorted(missing_columns)}")

print("\nSchema check passed.")
