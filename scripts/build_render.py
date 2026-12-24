"""Assemble the Render folder (chat only, guest mode, no Lab) in build/render/.

    .venv/Scripts/python scripts/build_render.py

If build/render/ is a git repo, its .git folder is kept, so afterwards you only
commit and push from there.
"""
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "build" / "render"
CODE = ["flybrain", "web", "config", "starter", "requirements-lock.txt", "LICENSE", "DATA_LICENSE.md"]
DATA = ["brain_weights.npz", "neuron_index.parquet", "brain_map.bin"]  # all the server reads
DOCKERFILE = REPO / "deploy" / "render" / "Dockerfile"
README = REPO / "deploy" / "render" / "README.md"
# Binary data goes through Git LFS (GitHub refuses plain files over 100 MB).
GITATTRIBUTES = "*.npz filter=lfs diff=lfs merge=lfs -text\n*.parquet filter=lfs diff=lfs merge=lfs -text\n" \
                "*.bin filter=lfs diff=lfs merge=lfs -text\n"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def add_notice() -> bool:
    """Say on the Render page only (English and Thai) that it has no AI."""
    link = ('<a href="https://github.com/paweenwat08/talk-with-fruit-fly" target="_blank" '
            'rel="noopener">talk-with-fruit-fly on GitHub</a>')
    notice_en = ('<p data-i18n-html="foot-keyword">This site currently uses keyword matching only '
                 f'(no AI yet due to budget limits). To use AI for better responses, check out {link}.</p>')
    notice_th = ('เว็บไซต์นี้ใช้แค่การจับคำ (keyword) ยังไม่มี AI เนื่องจากไม่มีตัง '
                 'หากต้องการใช้ AI เพื่อให้ได้คำตอบที่ดีขึ้น ดูได้ที่ '
                 + link.replace("on GitHub", "บน GitHub"))

    page = OUT / "web" / "index.html"
    html = page.read_text(encoding="utf-8")
    i18n = OUT / "web" / "i18n.js"
    js = i18n.read_text(encoding="utf-8")
    if "</footer>" not in html or '"foot-data":' not in js:
        return False
    page.write_text(html.replace("</footer>", notice_en + "\n  </footer>", 1), encoding="utf-8")
    entry = f'"foot-keyword":\n    {json.dumps(notice_th, ensure_ascii=False)},\n  "foot-data":'
    i18n.write_text(js.replace('"foot-data":', entry, 1), encoding="utf-8")
    return True


def main() -> int:
    # Check everything before deleting the old build.
    required = [REPO / n for n in CODE] + [REPO / "data" / "processed" / d for d in DATA] + [DOCKERFILE, README]
    missing = [str(p.relative_to(REPO)) for p in required if not p.exists()]
    if missing:
        print("Missing files (for data, run scripts/setup_fly.py):", ", ".join(missing))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for item in OUT.iterdir():  # start clean, but keep the git repo
        if item.name == ".git":
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()
    for name in CODE:
        src = REPO / name
        shutil.copytree(src, OUT / name, ignore=SKIP) if src.is_dir() else shutil.copy2(src, OUT / name)
    (OUT / "data" / "processed").mkdir(parents=True)
    for d in DATA:
        shutil.copy2(REPO / "data" / "processed" / d, OUT / "data" / "processed" / d)
    shutil.copy2(DOCKERFILE, OUT / "Dockerfile")
    shutil.copy2(README, OUT / "README.md")
    (OUT / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    if not add_notice():
        print("Could not add the notice: web/index.html or web/i18n.js has changed")
        return 1
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file() and ".git" not in f.parts)
    print(f"Render folder ready: {OUT} ({size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())