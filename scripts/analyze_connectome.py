
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

EDGES_FILE = PROCESSED_DIR / "connectome_edges.parquet"
CELL_TYPES_FILE = RAW_DIR / "consolidated_cell_types.csv.gz"

if not EDGES_FILE.is_file():
    raise FileNotFoundError(EDGES_FILE)

if not CELL_TYPES_FILE.is_file():
    raise FileNotFoundError(CELL_TYPES_FILE)

edges_path = EDGES_FILE.as_posix().replace("'", "''")
types_path = CELL_TYPES_FILE.as_posix().replace("'", "''")

con = duckdb.connect()

query = f"""
    WITH outgoing AS (
        SELECT
            pre_root_id AS root_id,
            COUNT(*) AS outgoing_targets,
            SUM(synapse_count) AS outgoing_synapses
        FROM read_parquet('{edges_path}')
        GROUP BY pre_root_id
    ),
    cell_types AS (
        SELECT
            root_id,
            primary_type
        FROM read_csv_auto('{types_path}', compression='gzip')
    )
    SELECT
        o.root_id,
        c.primary_type,
        o.outgoing_targets,
        o.outgoing_synapses
    FROM outgoing o
    LEFT JOIN cell_types c USING (root_id)
    ORDER BY
        o.outgoing_synapses DESC,
        o.outgoing_targets DESC
    LIMIT 10
"""

result = con.execute(query).fetchdf()

print("=== Top 10 neurons by outgoing synapse weight ===")
print(result.to_string(index=False))

print("\nRows without a matching cell-type annotation:",
      int(result["primary_type"].isna().sum()))

con.close()
