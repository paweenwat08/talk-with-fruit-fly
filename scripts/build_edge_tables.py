
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/connections_princeton.csv.gz")
OUTPUT_DIR = Path("data/processed")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "pre_root_id",
        "post_root_id",
        "neuropil",
        "syn_count",
        "nt_type",
    ]

    df = pd.read_csv(RAW_PATH, usecols=columns)

    # Preserve neuropil and neurotransmitter distinctions.
    regional_edges = (
        df.groupby(
            ["pre_root_id", "post_root_id", "neuropil", "nt_type"],
            as_index=False,
            sort=False,
        )["syn_count"]
        .sum()
    )

    regional_path = OUTPUT_DIR / "edges_by_neuropil.csv.gz"
    regional_edges.to_csv(
        regional_path,
        index=False,
        compression="gzip",
    )

    # Aggregate across neuropils for a whole-brain,
    # directed neuron-pair graph.
    whole_brain_edges = (
        regional_edges.groupby(
            ["pre_root_id", "post_root_id", "nt_type"],
            as_index=False,
            sort=False,
        )["syn_count"]
        .sum()
    )

    whole_brain_path = OUTPUT_DIR / "edges_whole_brain.csv.gz"
    whole_brain_edges.to_csv(
        whole_brain_path,
        index=False,
        compression="gzip",
    )

    print(f"Regional edges: {len(regional_edges):,}")
    print(f"Whole-brain edges: {len(whole_brain_edges):,}")
    print(f"Saved: {regional_path}")
    print(f"Saved: {whole_brain_path}")


if __name__ == "__main__":
    main()
