
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

CONNECTIONS_FILE = RAW_DIR / "connections_princeton.csv.gz"
OUTPUT_FILE = OUTPUT_DIR / "connectome_edges.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not CONNECTIONS_FILE.is_file():
    raise FileNotFoundError(CONNECTIONS_FILE)

# Use a local analytical database to aggregate the compressed CSV.
con = duckdb.connect()

source = str(CONNECTIONS_FILE).replace("\\", "/")
destination = str(OUTPUT_FILE).replace("\\", "/")

con.execute(f"""
    COPY (
        SELECT
            pre_root_id,
            post_root_id,
            SUM(syn_count)::BIGINT AS synapse_count,
            COUNT(*) AS neuropil_records,
            COUNT(DISTINCT neuropil) AS neuropil_count
        FROM read_csv_auto('{source}', compression='gzip')
        GROUP BY pre_root_id, post_root_id
    )
    TO '{destination}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


result = con.execute(f"""
    SELECT
        COUNT(*) AS edge_count,
        COUNT(DISTINCT pre_root_id) AS source_neurons,
        COUNT(DISTINCT post_root_id) AS target_neurons,
        MIN(synapse_count) AS min_weight,
        MAX(synapse_count) AS max_weight
    FROM read_parquet('{destination}')
""")

summary = result.fetchone()

if summary is None:
    raise RuntimeError("Failed to retrieve connectome summary.")

print("=== Connectome edge table ===")
print(f"Output: {OUTPUT_FILE}")
print(f"Unique directed edges: {summary[0]:,}")
print(f"Source neurons: {summary[1]:,}")
print(f"Target neurons: {summary[2]:,}")
print(f"Minimum edge weight: {summary[3]:,}")
print(f"Maximum edge weight: {summary[4]:,}")

con.close()
