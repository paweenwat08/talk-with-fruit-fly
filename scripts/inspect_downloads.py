
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def find_file(product: str) -> Path:
    matches = list(RAW_DIR.glob(f"{product}.csv*"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one file for {product}; found {len(matches)}"
        )
    return matches[0]


def inspect_csv(path: Path) -> None:
    print(f"\nFile: {path.name}")
    print(f"Size: {path.stat().st_size:,} bytes")

    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        preview = pd.read_csv(f, nrows=5)

    print("\nColumns:")
    for column in preview.columns:
        print(f"  - {column}")

    print("\nFirst five rows:")
    print(preview.to_string(index=False))

    print("\nDtypes:")
    print(preview.dtypes.to_string())



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "product",
        choices=["cell_types", "connections"],
    )
    args = parser.parse_args()

    product = {
        "cell_types": "consolidated_cell_types",
        "connections": "connections_princeton",
    }[args.product]

    inspect_csv(find_file(product))
