
from pathlib import Path

import pandas as pd

METRICS_PATH = Path(
    "data/processed/neuron_graph_metrics.csv.gz"
)
CELL_TYPES_PATH = Path(
    "data/raw/consolidated_cell_types.csv.gz"
)
OUTPUT_PATH = Path(
    "data/processed/neuron_graph_metrics_annotated.csv.gz"
)


def main():
    metrics = pd.read_csv(METRICS_PATH)
    cell_types = pd.read_csv(CELL_TYPES_PATH)

    # Preserve neuron IDs as integer identifiers.
    metrics["root_id"] = metrics["root_id"].astype("int64")
    cell_types["root_id"] = cell_types["root_id"].astype("int64")

    if cell_types["root_id"].duplicated().any():
        raise ValueError(
            "Cell-type annotations contain duplicate root_id values. "
            "Inspect them before joining."
        )

    enriched = metrics.merge(
        cell_types,
        on="root_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched = int((enriched["_merge"] == "both").sum())
    unmatched = int((enriched["_merge"] == "left_only").sum())

    print(f"Graph neurons: {len(metrics):,}")
    print(f"Matched annotations: {matched:,}")
    print(f"Unmatched annotations: {unmatched:,}")

    print("\nMost common primary types:")
    print(
        enriched["primary_type"]
        .value_counts(dropna=False)
        .head(20)
    )

    enriched = enriched.drop(columns="_merge")
    enriched.to_csv(OUTPUT_PATH, index=False, compression="gzip")

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
