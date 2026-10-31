import pytest


@pytest.fixture(autouse=True)
def _settings_in_tmp(tmp_path, monkeypatch):
    """No test may read or write the real .env.flybrain.json: point FLYBRAIN_SETTINGS at tmp_path."""
    monkeypatch.setenv("FLYBRAIN_SETTINGS", str(tmp_path / "settings" / ".env.flybrain.json"))


_STANDARD_FEELINGS = (  # mirrors config/feelings.yaml (test_feelings checks the real file)
    ("sweet", "Sweet craving", "sugar"), ("thirst", "Thirst", "water"), ("disgust", "Disgust", "bitter"),
    ("fear", "Fear", "looming"), ("touch", "Touch", "antenna_touch"),
    ("voice", "Hearing your voice", "hearing"), ("good", "Good", "sugar", "low"), ("bad", "Bad", "bitter", "low"),
    ("hunger", "Hunger", None),
)


def with_feelings(config):
    """`config` with the standard feelings whose channel it has (plus the can't-feel-yet ones)."""
    from flybrain.models import Feeling
    config.feelings = {fid: Feeling(fid, label, f"{label} meaning", ch, *cap) for fid, label, ch, *cap in _STANDARD_FEELINGS
                       if ch is None or ch in config.channels}
    return config
