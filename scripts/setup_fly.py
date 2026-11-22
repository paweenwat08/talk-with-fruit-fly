"""Set up Talk with a fruit fly in one command: checks every step, skips what's done, does what it
can by itself, and says exactly what to do for the rest.

  .venv/Scripts/python scripts/setup_fly.py           # set up (downloads and builds what's missing)
  .venv/Scripts/python scripts/setup_fly.py --check   # only report, change nothing

Required: Python packages, the FlyWire connectome (needs your free Codex API token in
CODEX_API_TOKEN) and the brain weights built from it. Optional: neuron positions for the brain map
(public download, no token) and the starter fly (shipped in starter/).
"""
import importlib.util
import os
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["numpy", "pandas", "scipy", "pyarrow", "yaml", "fastapi", "uvicorn", "httpx"]
CONNECTIONS = "data/raw/connections_princeton.csv.gz"
CELL_TYPES = "data/raw/consolidated_cell_types.csv.gz"
WEIGHTS = ("data/processed/brain_weights.npz", "data/processed/neuron_index.parquet")
ANNOTATIONS = "data/raw/flywire_annotations/Supplemental_file1_neuron_annotations.tsv"
ANNOTATIONS_URL = ("https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/"
                   "supplemental_files/Supplemental_file1_neuron_annotations.tsv")
BRAIN_MAP = "data/processed/brain_map.bin"
TOKEN_HELP = ("Get a free FlyWire Codex API token (sign in at https://codex.flywire.ai, then open your "
              "account / API token page), set it as CODEX_API_TOKEN in your environment, and run this again. "
              "The data is FlyWire v783, CC BY-NC 4.0 (docs/dataset.md).")


@dataclass
class Step:
    name: str
    required: bool
    done: Callable[[], bool]
    run: Callable[[], None] | None  # None: the person has to do it (see help)
    help: str


def download_annotations(root: Path) -> None:
    out = root / ANNOTATIONS
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    req = urllib.request.Request(ANNOTATIONS_URL, headers={"User-Agent": "talk-with-fruit-fly-setup"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    with open(tmp, "rb") as f:
        if not f.read(200).startswith(b"supervoxel_id\troot_id"):
            tmp.unlink()
            raise ValueError("the download isn't the FlyWire annotation table")
    tmp.replace(out)


def build_brain_map(root: Path) -> None:
    sys.path.insert(0, str(root))
    from flybrain import brain_map
    brain_map.build_positions(root / ANNOTATIONS, root / WEIGHTS[1], root / BRAIN_MAP)


def _have(root: Path, *files: str) -> Callable[[], bool]:
    return lambda: all((root / f).is_file() for f in files)


def steps(root: Path, env, runner) -> list[Step]:
    py = sys.executable
    token = bool(env.get("CODEX_API_TOKEN"))

    def download(product):
        return (lambda: runner([py, str(root / "scripts" / "download_codex.py"), product])) if token else None

    return [
        Step("Python 3.10+", True, lambda: sys.version_info >= (3, 10), None,
             "Install Python 3.10 or newer from https://www.python.org/downloads/"),
        Step("Python packages", True, lambda: all(importlib.util.find_spec(p) for p in PACKAGES), None,
             "Run: .venv/Scripts/python -m pip install -r requirements.txt"),
        Step("FlyWire connections", True, _have(root, CONNECTIONS), download("connections"), TOKEN_HELP),
        Step("FlyWire cell types", True, _have(root, CELL_TYPES), download("cell_types"), TOKEN_HELP),
        Step("Brain weights", True, _have(root, *WEIGHTS),
             lambda: runner([py, str(root / "scripts" / "build_brain_weights.py")]),
             "Run: .venv/Scripts/python scripts/build_brain_weights.py"),
        Step("Neuron positions (brain map)", False, _have(root, ANNOTATIONS), lambda: download_annotations(root),
             "Optional: without it the brain map button is hidden. Download " + ANNOTATIONS_URL + " to " + ANNOTATIONS),
        Step("Brain map file", False, _have(root, BRAIN_MAP), lambda: build_brain_map(root),
             "Optional: the server also builds it on first use"),
        Step("Starter fly", False, lambda: (root / "starter" / "Words").is_dir(), None,
             "Optional: restore starter/ from git, or run scripts/build_starter_fly.py"),
    ]


def run_steps(all_steps, check_only: bool) -> bool:
    ok = True
    for s in all_steps:
        if s.done():
            print(f"[ok] {s.name}")
            continue
        if check_only or s.run is None:
            print(f"[..] {s.name}: not done. {s.help}")
            if s.required:
                ok = False
                if not check_only:
                    print("Stopped here: this step is needed before the next ones.")
                    return False
            continue
        print(f"[..] {s.name}: working on it...", flush=True)
        try:
            s.run()
        except Exception as e:  # noqa: BLE001 - reported to the person
            print(f"[!!] {s.name} failed: {e}. {s.help}")
            if s.required:
                return False
            continue
        if s.done():
            print(f"[ok] {s.name}")
        else:
            print(f"[!!] {s.name} didn't finish. {s.help}")
            if s.required:
                return False
    if ok and not check_only:
        print("\nReady. Start the server:\n  .venv/Scripts/python -m uvicorn flybrain.api:create_app --factory --port 8000\n"
              "then open http://localhost:8000 . Typed messages use keywords until you pick an AI translator in Settings.")
    return ok


def main() -> int:
    check_only = "--check" in sys.argv
    runner = lambda cmd: subprocess.run(cmd, check=True).returncode  # noqa: E731
    return 0 if run_steps(steps(ROOT, os.environ, runner), check_only) else 1


if __name__ == "__main__":
    sys.exit(main())
