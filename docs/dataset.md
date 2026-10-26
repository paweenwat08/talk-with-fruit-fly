# Dataset Documentation

## Dataset

- **Name:** FlyWire FAFB Connectome
- **Dataset version:** v783
- **Snapshot:** October 2023
- **Source:** [FlyWire Codex](https://codex.flywire.ai/)
- **License stated by FlyWire:** CC BY-NC 4.0
- **License details:** https://creativecommons.org/licenses/by-nc/4.0/

## Downloaded Data

- `connections_princeton.csv.gz`
- `consolidated_cell_types.csv.gz`

## Processing

The connection data was inspected and transformed into regional and whole-brain edge tables. Neuron graph metrics were calculated, and cell-type annotations were joined to the graph metrics.

Derived outputs should be documented as processed data, not as untouched original datasets.

## Important Limitations

- The connectome represents reconstructed anatomical connectivity, not a complete model of neuronal activity or behavior.
- Dataset annotations may be incomplete.
- The source dataset's license and attribution requirements must be respected.
- Commercial use requires separate review of the applicable permissions.

## Reproducibility

Record the download date, source URLs, script versions, and validation results for each dataset used.