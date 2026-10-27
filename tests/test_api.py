from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from flybrain import api


class StubService:
    def __init__(self):
        self.config = SimpleNamespace(channels={
            "sugar": SimpleNamespace(id="sugar", label="Sugar", emoji="x", example="cake", note=None,
                                     chip_intensity="med"),
        })
        self.talk_calls = []
        self.stim_calls = []
        self.boom = False

    def talk(self, message):
        if self.boom:
            raise RuntimeError("secret stack")
        self.talk_calls.append(message)
        return {"translation": {"channels": [], "unmapped": None}, "reading": None,
                "sim_info": None, "citations": [], "notes": [], "error": None}

    def stimulate(self, channels):
        if self.boom:
            raise RuntimeError("secret stack")
        self.stim_calls.append(channels)
        return {"error": None, "translation": {"channels": [], "unmapped": None}}


@pytest.fixture
def stub():
    return StubService()


@pytest.fixture
def client(stub):
    return TestClient(api.create_app(stub))


def test_channels_lists_enabled(client):
    r = client.get("/api/channels")
    assert r.status_code == 200
    assert r.json() == [{"id": "sugar", "label": "Sugar", "emoji": "x", "example": "cake", "note": None,
                         "chip_intensity": "med"}]


def test_talk_ok(client, stub):
    r = client.post("/api/talk", json={"message": "  hello  "})
    assert r.status_code == 200
    assert r.json()["error"] is None
    assert stub.talk_calls == ["hello"]


def test_talk_empty_422(client):
    assert client.post("/api/talk", json={"message": "   "}).status_code == 422


def test_talk_501_chars_422(client):
    assert client.post("/api/talk", json={"message": "a" * 501}).status_code == 422


def test_talk_500_thai_chars_ok(client):
    assert client.post("/api/talk", json={"message": "น" * 500}).status_code == 200


def test_stimulate_ok(client, stub):
    r = client.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "high"}]})
    assert r.status_code == 200
    assert stub.stim_calls == [[("sugar", "high")]]


def test_stimulate_bad_intensity_422(client):
    r = client.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "max"}]})
    assert r.status_code == 422


def test_stimulate_empty_and_duplicate_422(client):
    assert client.post("/api/stimulate", json={"channels": []}).status_code == 422
    dup = {"channels": [{"id": "sugar", "intensity": "low"}, {"id": "sugar", "intensity": "high"}]}
    assert client.post("/api/stimulate", json=dup).status_code == 422


def test_unexpected_exception_is_internal_error(stub):
    stub.boom = True
    c = TestClient(api.create_app(stub))
    for r in (c.post("/api/talk", json={"message": "hi"}),
              c.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "low"}]})):
        assert r.status_code == 200
        assert r.json()["error"] == "internal error"
        assert "secret" not in r.text


def test_static_mounted(client):
    assert client.get("/").status_code == 200


def test_missing_weights_exits(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "WEIGHTS_NPZ", tmp_path / "w.npz")
    monkeypatch.setattr(api, "NEURON_INDEX", tmp_path / "i.parquet")
    with pytest.raises(SystemExit) as e:
        api.create_app()
    assert str(e.value) == "Missing brain weights. Run: .venv/Scripts/python scripts/build_brain_weights.py"
