# Connectome Data Provenance

## Dataset

- **Project:** FlyWire
- **Explorer:** Codex
- **Dataset:** FAFB — Female Adult Fly Brain
- **Intended snapshot:** v783
- **Snapshot date:** October 2023
- **Data products:**
  - `consolidated_cell_types`
  - `connections_princeton`
- **Download source:** https://codex.flywire.ai/api/download
- **Resource endpoint:** https://codex.flywire.ai/api/download_resource
- **License stated by FlyWire for the public release:** CC BY-NC 4.0
- **License details:** https://creativecommons.org/licenses/by-nc/4.0/

The project uses FlyWire Codex data associated with the FAFB connectome. The download workflow identified `connections_princeton` as targeting snapshot v783.

The intended snapshot is v783, documented as the October 2023 release. However, the available local records do not independently verify the exact snapshot provenance of every downloaded file. Annotation layers may also be updated independently of the original connectome snapshot.

## Downloaded Files

| Data product | Local file | File size (bytes) | SHA-256 |
|---|---|---:|---|
| `connections_princeton` | `data/raw/connections_princeton.csv.gz` | 68,456,801 | `445F996BF6C4B1803B9BA186189138A3061FF8623AA94C0ABCF38AF30A5BD48B` |
| `consolidated_cell_types` | `data/raw/consolidated_cell_types.csv.gz` | 901,707 | `8ABA246D71DC40361677493629972CE3883048C3D02010ADC42BDA22962A1A2D` |

### Download Record

- **Download date:** 2026-10-26
- **Download time (UTC):** Not recorded
- **Source:** FlyWire Codex
- **Snapshot:** Intended v783; see the verification limitation above.
- **Checksum method:** PowerShell `Get-FileHash -Algorithm SHA256`
- **Authentication tokens:** Must not be included in committed documentation.

The date above is based on the project work record. Exact download timestamps were not recorded.

## Reproducibility

For each downloaded file, record the following information whenever available:

- Download date and time in UTC
- Dataset name and snapshot version
- Data-product identifier
- Exact source URL or resource identifier, excluding authentication tokens
- File size in bytes
- SHA-256 checksum
- Observed columns, data types, and row count
- Missing-value and duplicate-row checks
- Any filtering, transformations, or aggregation
- Script versions or Git commit used to generate processed outputs

SHA-256 checksums help verify whether files match the locally recorded versions. A checksum alone does not establish the dataset's source, snapshot, or license.

## Processing Outputs

The following processed datasets are generated from the downloaded source data:

- `data/processed/edges_by_neuropil.csv.gz`
- `data/processed/edges_whole_brain.csv.gz`
- `data/processed/neuron_graph_metrics.csv.gz`
- `data/processed/neuron_graph_metrics_annotated.csv.gz`

### Processing Scripts

- `scripts/inspect_downloads.py`
- `scripts/analyze_connections.py`
- `scripts/build_edge_tables.py`
- `scripts/validate_edge_tables.py`
- `scripts/analyze_graph.py`
- `scripts/enrich_neurons.py`

### Validation Results

Validation of the raw connection data and generated edge tables produced the following results:

| Check | Result |
|---|---:|
| Raw connection rows | 5,342,446 |
| Raw total synapse count | 50,666,648 |
| Regional edge-table rows | 5,342,446 |
| Whole-brain directed edges | 3,732,460 |
| Regional edge-table synapse total | 50,666,648 |
| Whole-brain edge-table synapse total | 50,666,648 |

The validation script confirmed that the raw connection data and both edge tables preserve the total synapse count. The whole-brain edge count matches the number of unique directed neuron pairs found in the connection data.

The graph analysis identified 138,584 unique neuron IDs in the connection edge list. This number represents neurons appearing as pre- or postsynaptic IDs in that table; it should not be interpreted as the total number of neurons in the full FAFB dataset.

## Scientific Limitations

- A connectome describes reconstructed anatomical connections. It is not a direct recording of neural activity.
- Cell-type labels and neurotransmitter annotations may have different evidence levels and uncertainties.
- A synapse count is not, by itself, a measurement of synaptic efficacy or connection strength in a physiological sense.
- Structural graph metrics describe properties of the reconstructed network and do not, by themselves, establish a neuron's biological importance.
- Predicted behavior must be distinguished from observed experimental results.
- Missing annotations or incomplete reconstruction may affect downstream analyses.
- Results should be interpreted in the context of the selected dataset version and the methods used to process it.

## Licensing and Attribution

FlyWire's public release is stated to be available under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license.

The license generally requires appropriate attribution, a link to the license, and an indication of changes where applicable. It does not grant permission for uses that qualify as commercial under the license.

Before redistributing source or processed data, or using the dataset in a commercial product or service, review the applicable license terms and any additional conditions. The license for the dataset does not automatically determine the license of this project's original code or third-party dependencies.

## Citation

Consult the official FlyWire citation guidelines and the publications associated with the selected dataset before publishing results.

- FlyWire guidelines: https://flywire.ai/guidelines
- Codex: https://codex.flywire.ai/
- FAFB connectome publication: https://www.nature.com/articles/s41586-024-07558-y

When publishing results, cite the relevant dataset and scientific publications according to the official guidance. Document the exact dataset version used so that analyses can be interpreted and reproduced.