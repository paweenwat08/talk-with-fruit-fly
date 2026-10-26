
from pathlib import Path

import pandas as pd

# Find the project root (the parent of scripts/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "consolidated_cell_types.csv.gz"

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

# This annotation file is small enough to inspect in full.
df = pd.read_csv(DATA_FILE)

print("=== Dataset overview ===")
print(f"File: {DATA_FILE.name}")
print(f"Total rows: {len(df):,}")
print(f"Total columns: {len(df.columns)}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\n=== Data quality ===")
print(f"Duplicate root_id rows: {df['root_id'].duplicated().sum():,}")
print(f"Missing root_id: {df['root_id'].isna().sum():,}")
print(f"Missing primary_type: {df['primary_type'].isna().sum():,}")
print(
    "Missing additional_type(s): "
    f"{df['additional_type(s)'].isna().sum():,}"
)

print("\n=== Primary cell types ===")
print(f"Unique primary types: {df['primary_type'].nunique():,}")
print("\nTop 20 primary types by row count:")
print(df["primary_type"].value_counts().head(20).to_string())

print("\n=== Example records ===")
print(df.head(10).to_string(index=False))
