
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/connections_princeton.csv.gz")
REGIONAL = Path("data/processed/edges_by_neuropil.csv.gz")
WHOLE_BRAIN = Path("data/processed/edges_whole_brain.csv.gz")


def summarize(path):
    rows = 0
    synapses = 0

    for chunk in pd.read_csv(
        path,
        usecols=["syn_count"],
        chunksize=250_000,
    ):
        rows += len(chunk)
        synapses += int(chunk["syn_count"].sum())

    return rows, synapses


def main():
    paths = {
        "Raw": RAW,
        "Regional": REGIONAL,
        "Whole brain": WHOLE_BRAIN,
    }

    results = {}

    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

        rows, synapses = summarize(path)
        results[name] = (rows, synapses)

        print(f"\n{name}")
        print(f"  Rows: {rows:,}")
        print(f"  Total synapses: {synapses:,}")

    raw_synapses = results["Raw"][1]

    for name in ("Regional", "Whole brain"):
        assert results[name][1] == raw_synapses, (
            f"Synapse total mismatch: {name}"
        )

    assert results["Whole brain"][0] == 3_732_460, (
        "Unexpected whole-brain edge count; "
        "investigate before proceeding."
    )

    print("\nPASS: synapse totals are preserved.")
    print("PASS: whole-brain edge count matches "
          "the inspected unique-pair count.")


if __name__ == "__main__":
    main()
