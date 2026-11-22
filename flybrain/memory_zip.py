"""A fly's memory as one .zip file: export from the vault, read back for import.

Only the parts that make up the fly go in (the same parts as the starter fly: Words/, Memory/,
Answers/, Experiments/, Fly.md); archives and the person's own notes stay out. Reading checks every
entry, so an imported file can only put notes (.md) and arrays (.npz) into those parts. Arrays are
loaded later with allow_pickle=False, so they can't run code."""
import io
import zipfile
from pathlib import Path, PurePosixPath

PARTS = ("Words", "Memory", "Answers", "Experiments", "Fly.md")
SUFFIXES = (".md", ".npz")
MAX_FILES = 2000
MAX_TOTAL = 50 * 1024 * 1024  # unpacked bytes; a real fly is a few hundred KB

NOT_A_FLY = "This isn't a fly memory file."


def pack(root: Path) -> bytes:
    root = Path(root)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in PARTS:
            part = root / name
            files = [part] if part.is_file() else sorted(p for p in part.rglob("*") if p.is_file())
            for f in files:
                if f.suffix in SUFFIXES:
                    z.write(f, f.relative_to(root).as_posix())
    return buf.getvalue()


def _safe(name: str) -> bool:
    p = PurePosixPath(name)
    return (not p.is_absolute() and "\\" not in name and ":" not in name and ".." not in p.parts
            and p.suffix in SUFFIXES and (p.parts[0] in PARTS[:-1] and len(p.parts) > 1 or name == "Fly.md"))


def read(data: bytes) -> dict:
    """{relative path: bytes}; ValueError (a message for the person) if it isn't a fly's memory."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError(NOT_A_FLY) from None
    with z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        if len(entries) > MAX_FILES or sum(i.file_size for i in entries) > MAX_TOTAL:
            raise ValueError("This file is too big to be a fly's memory.")
        if not all(_safe(i.filename) for i in entries):
            raise ValueError(NOT_A_FLY)
        files = {}
        total = 0
        for i in entries:
            files[i.filename] = z.read(i)
            total += len(files[i.filename])  # sizes in the header can lie
            if total > MAX_TOTAL:
                raise ValueError("This file is too big to be a fly's memory.")
    if not any(n.startswith(("Words/", "Memory/")) or n == "Answers/answers.npz" for n in files):
        raise ValueError(NOT_A_FLY)
    return files
