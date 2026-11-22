import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_fly.py"
spec = importlib.util.spec_from_file_location("setup_fly", SCRIPT)
setup_fly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup_fly)


class Runner:
    """Records commands; `make` lists files a command 'creates' so the step turns done."""

    def __init__(self, root, make=None):
        self.root, self.make, self.cmds = root, make or {}, []

    def __call__(self, cmd):
        self.cmds.append(cmd)
        for f in self.make.get(cmd[-1], []):
            p = self.root / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        return 0


def names(steps):
    return [s.name for s in steps]


def test_step_order(tmp_path):
    steps = setup_fly.steps(tmp_path, {}, Runner(tmp_path))
    assert names(steps) == ["Python 3.10+", "Python packages", "FlyWire connections", "FlyWire cell types",
                            "Brain weights", "Neuron positions (brain map)", "Brain map file", "Starter fly"]
    assert [s.required for s in steps] == [True, True, True, True, True, False, False, False]


def test_missing_token_stops_with_help(tmp_path, capsys):
    run = Runner(tmp_path)
    ok = setup_fly.run_steps(setup_fly.steps(tmp_path, {}, run), check_only=False)
    out = capsys.readouterr().out
    assert ok is False
    assert "CODEX_API_TOKEN" in out and "codex.flywire.ai" in out
    assert not any("download_codex.py" in " ".join(c) for c in run.cmds)  # no token: nothing downloaded


def test_token_downloads_then_builds(tmp_path, monkeypatch, capsys):
    run = Runner(tmp_path, make={
        "connections": ["data/raw/connections_princeton.csv.gz"],
        "cell_types": ["data/raw/consolidated_cell_types.csv.gz"],
        str(tmp_path / "scripts" / "build_brain_weights.py"): ["data/processed/brain_weights.npz",
                                                                 "data/processed/neuron_index.parquet"],
    })
    monkeypatch.setattr(setup_fly, "download_annotations", lambda root: None)  # optional, may fail offline
    monkeypatch.setattr(setup_fly, "build_brain_map", lambda root: None)
    ok = setup_fly.run_steps(setup_fly.steps(tmp_path, {"CODEX_API_TOKEN": "t"}, run), check_only=False)
    assert ok is True
    joined = [" ".join(c) for c in run.cmds]
    assert any(j.endswith("download_codex.py connections") for j in joined)
    assert any(j.endswith("download_codex.py cell_types") for j in joined)
    assert any(j.endswith("build_brain_weights.py") for j in joined)
    assert "Start the server" in capsys.readouterr().out


def test_done_steps_are_skipped(tmp_path):
    for f in ("data/raw/connections_princeton.csv.gz", "data/raw/consolidated_cell_types.csv.gz",
              "data/processed/brain_weights.npz", "data/processed/neuron_index.parquet"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    run = Runner(tmp_path)
    steps = setup_fly.steps(tmp_path, {}, run)
    assert all(s.done() for s in steps[:5])
    assert setup_fly.run_steps([s for s in steps if s.required], check_only=False) is True
    assert run.cmds == []


def test_check_only_never_runs(tmp_path, capsys):
    run = Runner(tmp_path)
    assert setup_fly.run_steps(setup_fly.steps(tmp_path, {"CODEX_API_TOKEN": "t"}, run), check_only=True) is False
    assert run.cmds == []
    assert "not done" in capsys.readouterr().out


def test_optional_failure_does_not_block(tmp_path, monkeypatch, capsys):
    for f in ("data/raw/connections_princeton.csv.gz", "data/raw/consolidated_cell_types.csv.gz",
              "data/processed/brain_weights.npz", "data/processed/neuron_index.parquet"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")

    def offline(root):
        raise OSError("no internet")
    monkeypatch.setattr(setup_fly, "download_annotations", offline)
    ok = setup_fly.run_steps(setup_fly.steps(tmp_path, {}, Runner(tmp_path)), check_only=False)
    out = capsys.readouterr().out
    assert ok is True and "no internet" in out and "brain map" in out.lower()
