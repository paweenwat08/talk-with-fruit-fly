import os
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
        return {"translation": {"channels": [], "unmapped": None, "source": "keywords"},
                "reading": None,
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


def test_talk_returns_translation_source(client):
    r = client.post("/api/talk", json={"message": "sugar"})
    assert r.json()["translation"]["source"] == "keywords"


def test_internal_error_source_none(stub):
    stub.boom = True
    r = TestClient(api.create_app(stub)).post("/api/talk", json={"message": "hi"})
    assert r.json()["translation"]["source"] is None


def test_real_services_use_make_translator(monkeypatch):
    import flybrain.translators as tr
    from flybrain.settings import ActiveTranslator
    sentinel = object()
    seen = {}

    def fake(env, transport=None):
        seen["env"] = env
        return sentinel
    monkeypatch.setattr(tr, "make_translator", fake)
    active = api._translate_fn()
    assert isinstance(active, ActiveTranslator) and active.current() is sentinel
    assert seen["env"] is not os.environ  # a merged copy: settings never touch os.environ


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


@pytest.mark.parametrize("path", ["/", "/lab.html", "/lab.js", "/i18n.js", "/style.css"])
def test_page_files_are_rechecked(client, path):
    # without this, browsers keep an old lab.js after an update (half-translated pages)
    assert client.get(path).headers["cache-control"] == "no-cache"


def test_missing_weights_exits(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "WEIGHTS_NPZ", tmp_path / "w.npz")
    monkeypatch.setattr(api, "NEURON_INDEX", tmp_path / "i.parquet")
    with pytest.raises(SystemExit) as e:
        api.create_app()
    assert str(e.value) == "Missing brain weights. Run: .venv/Scripts/python scripts/build_brain_weights.py"


class StubLab:
    def __init__(self):
        self.started = []
        self.jobs = {"j1": {"state": "done", "trials": [], "result": {"pi": 0.5}}}

    def start(self, req, fly):
        req.validate()
        self.started.append((req, fly))
        return "j1"

    def job(self, job_id):
        return self.jobs[job_id]

    def memory(self):
        return {"words": [], "warnings": []}

    def reset(self):
        return "C:/v/Archive/x"

    def odor(self, word):
        from flybrain.odor import normalize_word
        return {"word": normalize_word(word), "glomeruli": ["DA1", "DM1", "VA1d"]}

    def memories_for(self, text):
        return [{"word": "treat", "valence": "approach", "pi_vs_air": 0.4}] if "treat" in text else []

    def start_answers(self, raw):
        from flybrain.answers import parse_items
        self.answer_items = parse_items(raw)
        return "j1"

    def answers(self):
        return {"items": [], "score": None, "trained": None}

    def answer_for(self, text):
        return ({"cue": "hungry", "winner": "eat", "counts": {"eat": 80, "sleep": 20}, "n": 100}
                if "hungry" in text else None)


@pytest.fixture
def lab():
    return StubLab()


@pytest.fixture
def lclient(stub, lab):
    return TestClient(api.create_app(stub, lab))


def test_lab_run_ok(lclient, lab):
    r = lclient.post("/api/lab/run", json={"preset": "appetitive", "cs_plus": "Treat", "cs_minus": "tree",
                                           "fly": "memory"})
    assert r.status_code == 200 and r.json() == {"job_id": "j1"}
    req, fly = lab.started[0]
    assert (req.cs_plus, req.cs_minus, req.mode, fly) == ("treat", "tree", "optogenetic", "memory")


def test_lab_run_422_invalid_word(lclient, lab):
    for body in ({"preset": "appetitive", "cs_plus": "!!!"},
                 {"preset": "appetitive", "cs_plus": "x" * 31},
                 {"preset": "appetitive", "cs_plus": "tree", "cs_minus": "  "},
                 {"preset": "bogus", "cs_plus": "tree"},
                 {"preset": "appetitive", "cs_plus": "tree", "fly": "old"}):
        assert lclient.post("/api/lab/run", json=body).status_code == 422, body
    assert lab.started == []


def test_lab_run_409_same_word(lclient):
    r = lclient.post("/api/lab/run", json={"preset": "appetitive", "cs_plus": "tree", "cs_minus": "TREE!"})
    assert r.status_code == 409
    assert "pick two different words" in r.text


def test_lab_run_natural_mode_422(lclient, lab):
    r = lclient.post("/api/lab/run", json={"preset": "appetitive", "cs_plus": "tree", "mode": "natural"})
    assert r.status_code == 422
    assert "natural mode is not available in the rate model" in r.text
    assert lab.started == []


def test_lab_job_404(lclient):
    assert lclient.get("/api/lab/jobs/nope").status_code == 404
    assert lclient.get("/api/lab/jobs/j1").json()["state"] == "done"


def test_lab_memory_reset_odor(lclient):
    assert lclient.get("/api/lab/memory").json() == {"words": [], "warnings": []}
    assert lclient.post("/api/lab/reset", json={}).json() == {"archive": "C:/v/Archive/x"}
    assert lclient.get("/api/lab/odor", params={"word": " Tree "}).json() == {
        "word": "tree", "glomeruli": ["DA1", "DM1", "VA1d"]}
    assert lclient.get("/api/lab/odor", params={"word": "?!"}).status_code == 422


def test_talk_includes_memories(lclient):
    r = lclient.post("/api/talk", json={"message": "a treat for you"})
    assert r.json()["memories"] == [{"word": "treat", "valence": "approach", "pi_vs_air": 0.4}]


def test_stimulate_memories_empty(lclient):
    r = lclient.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "high"}]})
    assert r.json()["memories"] == []


def test_internal_error_has_memories(stub, lab):
    stub.boom = True
    c = TestClient(api.create_app(stub, lab))
    for r in (c.post("/api/talk", json={"message": "treat"}),
              c.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "low"}]})):
        assert r.json()["error"] == "internal error" and r.json()["memories"] == []


def test_memories_failure_does_not_break_talk(stub, lab):
    def boom(text):
        raise RuntimeError("secret")
    lab.memories_for = boom
    r = TestClient(api.create_app(stub, lab)).post("/api/talk", json={"message": "treat"})
    assert r.status_code == 200 and r.json()["error"] is None and r.json()["memories"] == []


def test_vault_env_resolved_absolute(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLYBRAIN_VAULT", "rel/vault")
    p = api._vault_path()
    assert p.is_absolute() and p == (tmp_path / "rel" / "vault").resolve()
    monkeypatch.delenv("FLYBRAIN_VAULT")
    assert api._vault_path() == api.DEFAULT_VAULT.resolve()


def test_lab_init_failure_keeps_chat_and_503s_lab(monkeypatch, tmp_path, stub):
    from flybrain import channels, service as service_mod, weights as weights_mod
    for name in ("w.npz", "i.parquet"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(api, "WEIGHTS_NPZ", tmp_path / "w.npz")
    monkeypatch.setattr(api, "NEURON_INDEX", tmp_path / "i.parquet")
    monkeypatch.setattr(weights_mod, "load_weights", lambda *a, **k: SimpleNamespace(index_of={}))
    monkeypatch.setattr(channels, "load_config", lambda *a, **k: SimpleNamespace(channels=dict.fromkeys(("sugar", "water", "bitter", "antenna_touch", "looming", "hearing"))))
    monkeypatch.setattr(service_mod, "FlyService", lambda *a, **k: stub)

    def boom(*a, **k):
        raise RuntimeError("vault locked")
    monkeypatch.setattr(api, "_build_lab", boom)
    c = TestClient(api.create_app())
    assert c.post("/api/talk", json={"message": "hi"}).status_code == 200
    for r in (c.get("/api/lab/memory"), c.post("/api/lab/reset"), c.get("/api/lab/odor?word=x")):
        assert r.status_code == 503
        assert r.json()["detail"] == "Lab unavailable: vault locked"


# -- teach the fly a word from chat (feeling layer part 2) -----------------------------

def test_teach_starts_memory_job(lclient, lab):
    r = lclient.post("/api/lab/teach", json={"word": "die", "feeling": "bad", "percent": 85})
    assert r.status_code == 200 and r.json() == {"job_id": "j1"}
    req, fly = lab.started[0]
    assert fly == "memory"
    assert (req.preset, req.cs_plus, req.cs_minus, req.signal, req.pairings, req.extinction) == \
        ("custom", "die", None, "punishment", 6, 0)


def test_teach_good_low(lclient, lab):
    lclient.post("/api/lab/teach", json={"word": "friends", "feeling": "good", "percent": 20})
    req, _ = lab.started[0]
    assert (req.signal, req.pairings) == ("reward", 2)


def test_teach_rejects_page_sent_strength(lclient, lab):
    r = lclient.post("/api/lab/teach", json={"word": "die", "feeling": "bad", "percent": 85, "pairings": 12})
    assert r.status_code == 422 and lab.started == []


@pytest.mark.parametrize("body", [
    {"word": "die", "feeling": "bad", "percent": 14},
    {"word": "die", "feeling": "fear", "percent": 90},
    {"word": "", "feeling": "bad", "percent": 85},
    {"word": "x" * 41, "feeling": "bad", "percent": 85},
])
def test_teach_invalid_is_422(lclient, lab, body):
    assert lclient.post("/api/lab/teach", json=body).status_code == 422 and lab.started == []


def test_teach_cross_site_refused(lclient, lab):
    raw = '{"word": "die", "feeling": "bad", "percent": 85}'
    assert lclient.post("/api/lab/teach", content=raw).status_code == 415
    assert lclient.post("/api/lab/teach", json={"word": "die", "feeling": "bad", "percent": 85},
                        headers={"Origin": "https://evil.example"}).status_code == 403
    assert lab.started == []


def test_teach_503_without_lab(stub):
    c = TestClient(api.create_app(stub, None, "vault locked"))
    r = c.post("/api/lab/teach", json={"word": "die", "feeling": "bad", "percent": 85})
    assert r.status_code == 503


def test_teach_rejects_word_longer_than_the_lab_allows(lclient, lab):
    r = lclient.post("/api/lab/teach", json={"word": "x" * 31, "feeling": "bad", "percent": 85})
    assert r.status_code == 422 and lab.started == []


@pytest.mark.parametrize("path,body", [
    ("/api/lab/run", '{"preset": "appetitive", "cs_plus": "treat", "fly": "memory"}'),
    ("/api/lab/reset", None),
])
def test_lab_writes_refuse_cross_site(lclient, lab, path, body):
    assert lclient.post(path, content=body).status_code == 415
    assert lclient.post(path, content=body or "{}", headers={"Content-Type": "application/json",
                                                              "Origin": "https://evil.example"}).status_code == 403
    assert lab.started == []


# -- train the fly to answer -----------------------------------------------------------

ANSWER_BODY = {"items": [{"cue": "hungry", "answer": "eat", "wrong": ["sleep"]}]}


def test_answers_train_starts_job(lclient, lab):
    r = lclient.post("/api/lab/answers/train", json=ANSWER_BODY)
    assert r.status_code == 200 and r.json() == {"job_id": "j1"}
    assert lab.answer_items[0].cue == "hungry"


def test_answers_train_422_with_message(lclient):
    r = lclient.post("/api/lab/answers/train", json={"items": []})
    assert r.status_code == 422 and r.json()["detail"] == "Add at least 1 question"


def test_answers_train_refuses_cross_origin(lclient):
    r = lclient.post("/api/lab/answers/train", json=ANSWER_BODY, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    r = lclient.post("/api/lab/answers/train", content="{}", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415


def test_answers_get(lclient):
    assert lclient.get("/api/lab/answers").json() == {"items": [], "score": None, "trained": None}


def test_talk_has_answer(lclient):
    assert lclient.post("/api/talk", json={"message": "hello"}).json()["answer"] is None
    assert lclient.post("/api/talk", json={"message": "hungry?"}).json()["answer"]["winner"] == "eat"


def test_stimulate_and_errors_have_no_answer(stub, lclient, lab):
    r = lclient.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "high"}]})
    assert r.json()["answer"] is None
    stub.boom = True
    c = TestClient(api.create_app(stub, lab))
    assert c.post("/api/talk", json={"message": "hungry"}).json()["answer"] is None


def test_answer_failure_does_not_break_talk(stub, lab):
    def boom(text):
        raise RuntimeError("secret")
    lab.answer_for = boom
    r = TestClient(api.create_app(stub, lab)).post("/api/talk", json={"message": "hungry"})
    assert r.status_code == 200 and r.json()["answer"] is None and "secret" not in r.text


def test_talk_without_lab_has_no_answer(client):
    assert client.post("/api/talk", json={"message": "hungry"}).json()["answer"] is None


def test_internal_error_has_activity_null(stub, lab):
    stub.boom = True
    c = TestClient(api.create_app(stub, lab))
    for r in (c.post("/api/talk", json={"message": "x"}),
              c.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "low"}]})):
        assert r.json()["error"] == "internal error" and r.json()["activity"] is None


def test_activity_passes_through_talk_and_stimulate(stub, lab, monkeypatch):
    act = {"n_active": 3}
    talk, stim = stub.talk, stub.stimulate
    monkeypatch.setattr(stub, "talk", lambda m: {**talk(m), "activity": act})
    monkeypatch.setattr(stub, "stimulate", lambda ch: {**stim(ch), "activity": act})
    c = TestClient(api.create_app(stub, lab))
    assert c.post("/api/talk", json={"message": "x"}).json()["activity"] == act
    assert c.post("/api/stimulate", json={"channels": [{"id": "sugar", "intensity": "low"}]}).json()["activity"] == act


def test_brain_map_404_message(monkeypatch, tmp_path, lclient):
    monkeypatch.setattr(api, "ANNOTATIONS_TSV", tmp_path / "missing.tsv")
    monkeypatch.setattr(api, "BRAIN_MAP_BIN", tmp_path / "brain_map.bin")
    r = lclient.get("/api/brain-map")
    assert r.status_code == 404
    assert r.json()["detail"] == "Run scripts/build_brain_map.py after downloading the FlyWire annotations"


def test_brain_map_serves_bytes(monkeypatch, tmp_path, lclient):
    from test_brain_map import _write_inputs
    tsv, idx = _write_inputs(tmp_path)
    monkeypatch.setattr(api, "ANNOTATIONS_TSV", tsv)
    monkeypatch.setattr(api, "NEURON_INDEX", idx)
    monkeypatch.setattr(api, "BRAIN_MAP_BIN", tmp_path / "brain_map.bin")
    r = lclient.get("/api/brain-map")
    assert r.status_code == 200 and r.content[:8] == b"FLYMAP1\0"
    assert r.headers["content-type"] == "application/octet-stream"


def test_starter_route(lclient, lab):
    lab.start_from_starter = lambda: "C:/v/Archive/y"
    assert lclient.post("/api/lab/starter", json={}).json() == {"archive": "C:/v/Archive/y"}
    r = lclient.post("/api/lab/starter", json={}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_starter_route_404_when_missing(lclient, lab):
    def missing():
        raise FileNotFoundError("starter")
    lab.start_from_starter = missing
    r = lclient.post("/api/lab/starter", json={})
    assert r.status_code == 404 and r.json()["detail"] == "The starter fly isn't in this copy of the project"


def test_brain_map_is_rechecked_by_browsers(monkeypatch, tmp_path, lclient):
    # after the brain weights are rebuilt, an old cached positions file would draw neurons in the wrong place
    from test_brain_map import _write_inputs
    tsv, idx = _write_inputs(tmp_path)
    monkeypatch.setattr(api, "ANNOTATIONS_TSV", tsv)
    monkeypatch.setattr(api, "NEURON_INDEX", idx)
    monkeypatch.setattr(api, "BRAIN_MAP_BIN", tmp_path / "brain_map.bin")
    assert lclient.get("/api/brain-map").headers["cache-control"] == "no-cache"


def test_export_route(lclient, lab):
    lab.export_zip = lambda: b"PK zip"
    r = lclient.get("/api/lab/export")
    assert r.status_code == 200 and r.content == b"PK zip"
    assert r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"] and ".zip" in r.headers["content-disposition"]


def test_import_route(lclient, lab):
    import base64
    got = []
    lab.import_zip = lambda data: got.append(data) or "C:/v/Archive/z"
    r = lclient.post("/api/lab/import", json={"zip": base64.b64encode(b"PK data").decode()})
    assert r.json() == {"archive": "C:/v/Archive/z"} and got == [b"PK data"]
    r = lclient.post("/api/lab/import", json={"zip": "aGk="}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_import_route_rejects_bad_file(lclient, lab):
    def bad(data):
        raise ValueError("This isn't a fly memory file.")
    lab.import_zip = bad
    r = lclient.post("/api/lab/import", json={"zip": "aGk="})
    assert r.status_code == 422 and r.json()["detail"] == "This isn't a fly memory file."
    assert lclient.post("/api/lab/import", json={"zip": "not base64!!"}).status_code == 422


# -- guest mode: a friend can chat and run fresh Lab experiments, but change nothing --------

@pytest.fixture
def gclient(stub, lab):
    return TestClient(api.create_app(stub, lab, guest=True))


def test_mode_route(lclient, gclient):
    assert lclient.get("/api/mode").json() == {"guest": False, "lab": True}
    assert gclient.get("/api/mode").json() == {"guest": True, "lab": True}


@pytest.mark.parametrize("method,path", [
    ("get", "/api/settings"), ("post", "/api/settings"), ("post", "/api/settings/test"),
    ("get", "/api/settings/ollama-models"), ("post", "/api/lab/reset"), ("post", "/api/lab/starter"),
    ("post", "/api/lab/import"), ("get", "/api/lab/export"), ("post", "/api/lab/teach"),
    ("post", "/api/lab/answers/train")])
def test_guest_cannot_change_or_read_private_things(gclient, method, path):
    r = getattr(gclient, method)(path, **({"json": {}} if method == "post" else {}))
    assert r.status_code == 403 and r.json()["detail"] == "Not available in guest mode"


def test_guest_server_has_no_settings_routes(gclient, lclient):
    """Not just blocked: a guest server never registers them, so no path trick can reach them."""
    def settings_paths(client):
        return [r.path for r in client.app.routes if getattr(r, "path", "").startswith("/api/settings")]
    assert settings_paths(gclient) == []
    assert "/api/settings" in settings_paths(lclient)


def test_guest_can_chat_and_run_fresh_lab(gclient, lab):
    assert gclient.post("/api/talk", json={"message": "hi"}).status_code == 200
    body = {"preset": "appetitive", "cs_plus": "treat", "cs_minus": "tree"}
    assert gclient.post("/api/lab/run", json={**body, "fly": "fresh"}).status_code == 200
    r = gclient.post("/api/lab/run", json={**body, "fly": "memory"})
    assert r.status_code == 403


def test_guest_messages_are_rate_limited(stub, lab):
    c = TestClient(api.create_app(stub, lab, guest=True))
    codes = [c.post("/api/talk", json={"message": "hi"}).status_code for _ in range(api.GUEST_PER_MINUTE + 1)]
    assert codes[:-1] == [200] * api.GUEST_PER_MINUTE and codes[-1] == 429


def test_guest_mode_from_env(stub, lab, monkeypatch):
    monkeypatch.setenv("FLYBRAIN_GUEST", "1")
    assert TestClient(api.create_app(stub, lab)).get("/api/mode").json() == {"guest": True, "lab": True}


# -- hosted server without the Lab (FLYBRAIN_NO_LAB=1): chat only ---------------------------

def test_no_lab_refuses_lab_routes_and_page_but_chat_works(stub, lab, monkeypatch):
    monkeypatch.setenv("FLYBRAIN_NO_LAB", "1")
    c = TestClient(api.create_app(stub, lab, guest=True), follow_redirects=False)
    assert c.get("/api/mode").json() == {"guest": True, "lab": False}
    body = {"preset": "appetitive", "cs_plus": "treat", "cs_minus": "tree", "fly": "fresh"}
    for r in (c.post("/api/lab/run", json=body), c.get("/api/lab/memory"), c.get("/api/lab/answers")):
        assert r.status_code == 403 and r.json()["detail"] == api.LAB_OFF
    r = c.get("/lab.html")
    assert r.status_code == 302 and r.headers["location"] == "/"
    assert c.post("/api/talk", json={"message": "hi"}).status_code == 200
