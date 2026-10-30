import pytest


@pytest.fixture(autouse=True)
def _settings_in_tmp(tmp_path, monkeypatch):
    """No test may read or write the real .env.flybrain.json: point FLYBRAIN_SETTINGS at tmp_path."""
    monkeypatch.setenv("FLYBRAIN_SETTINGS", str(tmp_path / "settings" / ".env.flybrain.json"))
