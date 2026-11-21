"""Build data/processed/brain_map.bin (neuron positions for the chat's brain map).

Needs the FlyWire annotation table (public, ~32 MB, Schlegel et al. 2024):
  https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
saved as data/raw/flywire_annotations/Supplemental_file1_neuron_annotations.tsv (git-ignored).
The server also builds the file on first use. Run: .venv/Scripts/python scripts/build_brain_map.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flybrain import brain_map  # noqa: E402
from flybrain.api import ANNOTATIONS_TSV, BRAIN_MAP_BIN, NEURON_INDEX  # noqa: E402

if not ANNOTATIONS_TSV.exists():
    raise SystemExit(f"Missing {ANNOTATIONS_TSV}; download it first (see this file's docstring).")
placed = brain_map.build_positions(ANNOTATIONS_TSV, NEURON_INDEX, BRAIN_MAP_BIN)
n = brain_map._count_in(BRAIN_MAP_BIN)
print(f"placed {placed} of {n} neurons -> {BRAIN_MAP_BIN} ({BRAIN_MAP_BIN.stat().st_size / 1e6:.2f} MB)")
