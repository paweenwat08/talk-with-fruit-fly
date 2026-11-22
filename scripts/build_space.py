"""Assemble the Hugging Face Space folder (chat only, guest mode, no Lab) in build/space/.

    .venv/Scripts/python scripts/build_space.py

If build/space/ is a git clone of your Space, its .git folder is kept, so afterwards you only
commit and push from there. See deploy/space/HOW_TO.md.
"""
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "build" / "space"
CODE = ["flybrain", "web", "config", "starter", "requirements-lock.txt", "LICENSE", "DATA_LICENSE.md"]
DATA = ["brain_weights.npz", "neuron_index.parquet", "brain_map.bin"]  # all the server reads
SPACE = REPO / "deploy" / "space"
# Hugging Face refuses plain files over 10 MB, so binary data goes through Git LFS.
GITATTRIBUTES = "*.npz filter=lfs diff=lfs merge=lfs -text\n*.parquet filter=lfs diff=lfs merge=lfs -text\n" \
                "*.bin filter=lfs diff=lfs merge=lfs -text\n"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def main() -> int:
    missing = [d for d in DATA if not (REPO / "data" / "processed" / d).exists()]
    if missing:
        print("Missing data files (run scripts/setup_fly.py first):", ", ".join(missing))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for item in OUT.iterdir():  # start clean, but keep the Space's git clone
        if item.name == ".git":
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()
    for name in CODE:
        src = REPO / name
        shutil.copytree(src, OUT / name, ignore=SKIP) if src.is_dir() else shutil.copy2(src, OUT / name)
    (OUT / "data" / "processed").mkdir(parents=True)
    for d in DATA:
        shutil.copy2(REPO / "data" / "processed" / d, OUT / "data" / "processed" / d)
    shutil.copy2(SPACE / "Dockerfile", OUT / "Dockerfile")
    shutil.copy2(SPACE / "README.md", OUT / "README.md")
    (OUT / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file() and ".git" not in f.parts)
    print(f"Space folder ready: {OUT} ({size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
