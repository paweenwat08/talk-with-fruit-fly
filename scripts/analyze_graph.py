from pathlib import Path

import pandas as pd

INPUT = Path("data/processed/edges_whole_brain.csv.gz")
OUTPUT = Path("data/processed")
CHUNK_SIZE = 250_000


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Load the aggregated edge table.
    edges = pd.read_csv(INPUT)

    print(f"Directed edges: {len(edges):,}")

    # Each row represents a directed neuron-pair edge.
    out_stats = (
        edges.groupby("pre_root_id")
        .agg(
            out_degree=("post_root_id", "nunique"),
            out_strength=("syn_count", "sum"),
        )
        .rename_axis("root_id")
    )

    in_stats = (
        edges.groupby("post_root_id")
        .agg(
            in_degree=("pre_root_id", "nunique"),
            in_strength=("syn_count", "sum"),
        )
        .rename_axis("root_id")
    )

    nodes = out_stats.join(in_stats, how="outer").fillna(0)

    for column in [
        "out_degree",
        "out_strength",
        "in_degree",
        "in_strength",
    ]:
        nodes[column] = nodes[column].astype("int64")

    nodes["total_degree"] = (
        nodes["out_degree"] + nodes["in_degree"]
    )
    nodes["total_strength"] = (
        nodes["out_strength"] + nodes["in_strength"]
    )

    nodes = nodes.sort_values(
        "total_strength",
        ascending=False,
    )

    nodes_path = OUTPUT / "neuron_graph_metrics.csv.gz"
    nodes.to_csv(nodes_path, compression="gzip")

    print(f"Unique nodes: {len(nodes):,}")
    print(f"Saved node metrics: {nodes_path}")

    print("\nTop 20 edges by synapse count:")
    print(
        edges.nlargest(20, "syn_count")[
            [
                "pre_root_id",
                "post_root_id",
                "syn_count",
                "nt_type",
            ]
        ].to_string(index=False)
    )

    print("\nTop 20 neurons by total strength:")
    print(
        nodes.head(20).to_string()
    )


if __name__ == "__main__":
    main()
