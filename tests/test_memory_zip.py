import io
import zipfile

import pytest

from flybrain import memory_zip


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_pack_and_read_round_trip(tmp_path):
    (tmp_path / "Words").mkdir()
    (tmp_path / "Words" / "honey.md").write_text("honey")
    (tmp_path / "Memory").mkdir()
    (tmp_path / "Memory" / "honey.npz").write_bytes(b"npz")
    (tmp_path / "Fly.md").write_text("fly")
    (tmp_path / "Archive").mkdir()
    (tmp_path / "Archive" / "old.md").write_text("old")  # archives are not part of the export
    (tmp_path / "Welcome.md").write_text("hi")
    files = memory_zip.read(memory_zip.pack(tmp_path))
    assert files == {"Words/honey.md": b"honey", "Memory/honey.npz": b"npz", "Fly.md": b"fly"}


@pytest.mark.parametrize("name", ["../evil.md", "/abs.md", "Words/../../x.md", "C:/x.md",
                                  r"Words\..\x.md", "Archive/x.md", "Words/x.exe", "Memory/x.py"])
def test_rejects_unsafe_or_foreign_paths(name):
    with pytest.raises(ValueError):
        memory_zip.read(_zip({"Words/ok.md": "ok", name: "x"}))


def test_rejects_zip_without_a_memory():
    with pytest.raises(ValueError):
        memory_zip.read(_zip({"Fly.md": "only notes"}))


def test_rejects_not_a_zip():
    with pytest.raises(ValueError):
        memory_zip.read(b"hello")


def test_rejects_too_big_inside():
    with pytest.raises(ValueError):
        memory_zip.read(_zip({"Words/a.md": "x" * (memory_zip.MAX_TOTAL + 1)}))
