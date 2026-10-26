
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/raw/connections_princeton.csv.gz")

def main():
    df = pd.read_csv(DATA_PATH)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nUnique neurons:")
    neurons = pd.concat([
        df["pre_root_id"],
        df["post_root_id"],
    ])
    print(neurons.nunique())

    print("\nNeuropil counts:")
    print(df["neuropil"].value_counts(dropna=False))

    print("\nNeurotransmitter counts:")
    print(df["nt_type"].value_counts(dropna=False))

    print("\nSynapse count summary:")
    print(df["syn_count"].describe())

    print("\nNon-positive synapse counts:")
    print((df["syn_count"] <= 0).sum())

    print("\nRepeated neuron pairs:")
    pairs = df.groupby(
        ["pre_root_id", "post_root_id"],
        dropna=False,
    ).size()

    
    print("\nRepeated-pair investigation:")

    pair_cols = ["pre_root_id", "post_root_id"]

    pair_region_counts = df.groupby(
        pair_cols, sort=False
    )["neuropil"].nunique()

    pair_nt_counts = df.groupby(
        pair_cols, sort=False
    )["nt_type"].nunique()

    pair_region_nt_counts = df.groupby(
        pair_cols + ["neuropil"], sort=False
    )["nt_type"].nunique()

    print(
        "Pairs appearing in multiple neuropils:",
        int((pair_region_counts > 1).sum()),
    )
    print(
        "Pairs with multiple neurotransmitter labels:",
        int((pair_nt_counts > 1).sum()),
    )
    print(
        "Pair-neuropil combinations with multiple "
        "neurotransmitter labels:",
        int((pair_region_nt_counts > 1).sum()),
    )

    print("\nSelf-connections:")
    print(int((df["pre_root_id"] == df["post_root_id"]).sum()))

    print("\nReciprocal neuron pairs:")
    unique_pairs = df[pair_cols].drop_duplicates()

    reversed_pairs = unique_pairs.rename(columns={
        "pre_root_id": "post_root_id",
        "post_root_id": "pre_root_id",
    })

    reciprocal = unique_pairs.merge(
        reversed_pairs,
        on=pair_cols,
        how="inner",
    )

    print(
        "Directed pairs with a reverse-direction pair:",
        len(reciprocal),
    )

    print(f"Unique neuron pairs: {len(pairs):,}")
    print(f"Pairs appearing in multiple rows: {(pairs > 1).sum():,}")

if __name__ == "__main__":
    main()
