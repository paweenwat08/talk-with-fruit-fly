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

### Neuron positions (brain map)

- `flywire_annotations/Supplemental_file1_neuron_annotations.tsv` (~32 MB, git-ignored), downloaded
  2026-11-21 from
  https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
  (Schlegel et al. 2024, *Whole-brain annotation and multi-connectome cell typing of Drosophila*).
  `root_id` is FlyWire 783; `pos_x/pos_y/pos_z` are anchor points in 4×4×40 nm voxels.
- Used only for `data/processed/brain_map.bin` (front-view x/y and a coarse class per model neuron;
  `scripts/build_brain_map.py`, also built by the server on first use). 138,571 of 138,584 model
  neurons have a position.
- **Licence:** none stated in that repository at download time (its README asks for citation).
  Cite Schlegel et al. 2024 and Dorkenwald et al. 2024; review the licence before any
  redistribution. Neither file is committed.

### Starter fly (`starter/`, committed)

A small vault snapshot (~215 kB) that the server copies into an empty vault: four learned words and six
trained answers. It is derived data, learned by the Lab's rate model from the FlyWire wiring with fixed
seeds; rebuild it with `.venv/Scripts/python scripts/build_starter_fly.py --force` (it refuses to write
unless every trained answer is right). Memory is keyed by FlyWire 783 synapse root IDs.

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