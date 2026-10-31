import json
import logging
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from flybrain import api
from flybrain import settings as st
from flybrain.service import FlyService
from flybrain.models import SimSettings
from test_service import Sim, _config, _weights

SECRET_OPENAI = "sk-openai-SECRET-abc"
SECRET_CLAUDE = "sk-ant-SECRET-xyz"


def ollama_up(models=("qwen3:8b", "llama3:latest")):
    def handle(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in models]})
        content = json.dumps({"feelings": [{"id": "thirst", "percent": 85}]})
        return httpx.Response(200, json={"message": {"content": content}})
    return httpx.MockTransport(handle)


def ollama_down():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    return httpx.MockTransport(refuse)


def _config_with_keywords():
    cfg = _config()
    cfg.channels["sugar"].keywords = {"en": ["sugar"], "th": []}
    cfg.channels["water"].keywords = {"en": ["water"], "th": []}
    return cfg


@pytest.fixture
def path():
    return st.settings_path(os.environ)


def _app(path, transport, settings=None, env=None):
    if settings:
        st.save_settings(path, settings)
    active = st.active_from_settings(path, env=env or {}, transport=transport)
    svc = FlyService(_weights(), _config_with_keywords(), SimSettings(), translate_fn=active, simulate_fn=Sim())
    return TestClient(api.create_app(svc, active=active)), svc


def test_settings_file_lives_in_tmp(path, tmp_path):
    assert tmp_path in path.parents
    c, _ = _app(path, ollama_down())
    c.post("/api/settings", json={"translator": "keyword"})
    assert path.exists()
    assert not (api.PROJECT_ROOT / ".env.flybrain.json").exists() or \
        (api.PROJECT_ROOT / ".env.flybrain.json").resolve() != path


def test_get_settings_view_and_active(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    body = c.get("/api/settings").json()
    assert body["translator"] == "keyword" and body["sources"]["translator"] == "file"
    assert body["active"] == "keywords"
    assert body["openai_api_key_set"] is False


def test_keys_never_in_responses_or_logs(path, caplog):
    caplog.set_level(logging.DEBUG)
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    r = c.post("/api/settings", json={"openai_api_key": SECRET_OPENAI, "anthropic_api_key": SECRET_CLAUDE,
                                      "openai_base_url": "https://api.example.test/v1", "openai_model": "m"})
    assert r.status_code == 200
    bodies = [r.text, c.get("/api/settings").text,
              c.post("/api/settings", json={"translator": "openai"}).text,
              c.post("/api/settings/test", json={"text": "sugar"}).text,
              c.post("/api/settings", json={"translator": "claude"}).text,
              c.get("/api/settings").text]
    for text in bodies + [caplog.text]:
        assert SECRET_OPENAI not in text and SECRET_CLAUDE not in text
    view = c.get("/api/settings").json()
    assert view["openai_api_key_set"] is True and view["anthropic_api_key_set"] is True
    assert SECRET_OPENAI not in os.environ.values() and SECRET_CLAUDE not in os.environ.values()


def test_remove_key(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword", "openai_api_key": SECRET_OPENAI})
    assert c.get("/api/settings").json()["openai_api_key_set"] is True
    view = c.post("/api/settings", json={"openai_api_key": None}).json()
    assert view["openai_api_key_set"] is False
    assert SECRET_OPENAI not in path.read_text(encoding="utf-8")


def test_unsent_fields_are_kept(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword", "openai_api_key": SECRET_OPENAI})
    c.post("/api/settings", json={"ollama_model": "llama3:latest"})
    assert st.load_settings(path) == {"translator": "keyword", "openai_api_key": SECRET_OPENAI,
                                      "ollama_model": "llama3:latest"}


def test_live_swap_without_restart(path):
    c, svc = _app(path, ollama_up(), {"translator": "ollama"})
    first = c.post("/api/talk", json={"message": "sugar"}).json()
    assert first["translation"]["source"] == "qwen3:8b (local, Ollama)"
    view = c.post("/api/settings", json={"translator": "keyword"}).json()
    assert view["active"] == "keywords"
    second = c.post("/api/talk", json={"message": "sugar"}).json()
    assert second["translation"]["source"] == "keywords · fixed strength"
    assert second["translation"]["channels"] == [{"id": "sugar", "intensity": "med"}]


def test_file_overrides_env_for_active(path):
    c, _ = _app(path, ollama_up(), {"translator": "keyword"}, env={"FLYBRAIN_TRANSLATOR": "ollama"})
    assert c.get("/api/settings").json()["active"] == "keywords"
    c2, _ = _app(path, ollama_up(), {"translator": None}, env={"FLYBRAIN_TRANSLATOR": "ollama"})
    body = c2.get("/api/settings").json()
    assert body["sources"]["translator"] == "env" and body["active"] == "qwen3:8b (local, Ollama)"


def test_ollama_models_listed(path):
    c, _ = _app(path, ollama_up(), {"translator": "keyword"})
    assert c.get("/api/settings/ollama-models").json() == {"reachable": True,
                                                           "models": ["llama3:latest", "qwen3:8b"]}


def test_ollama_models_unreachable(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    assert c.get("/api/settings/ollama-models").json() == {"reachable": False, "models": []}


def test_test_endpoint_runs_current_translator_without_simulating(path):
    c, svc = _app(path, ollama_down(), {"translator": "keyword"})
    calls_before = len(svc._simulate.calls)
    body = c.post("/api/settings/test", json={}).json()
    assert body["source"] == "keywords · fixed strength"
    assert body["channels"] == [{"id": "sugar", "intensity": "med"}, {"id": "water", "intensity": "med"}]
    assert body["unmapped"] is None and isinstance(body["seconds"], float)
    assert len(svc._simulate.calls) == calls_before
    body = c.post("/api/settings/test", json={"text": "hello"}).json()
    assert body["channels"] == [] and body["unmapped"]


@pytest.mark.parametrize("payload", [
    {"translator": "gpt5"},
    {"ollama_host": "ftp://x"},
    {"ollama_host": "127.0.0.1:11434"},
    {"openai_base_url": "javascript:alert(1)"},
    {"openai_model": "m" * 301},
    {"openai_api_key": "k" * 301},
    {"translator": 3},
    {"unknown": "x"},
])
def test_validation_422(path, payload):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    assert c.post("/api/settings", json=payload).status_code == 422
    assert st.load_settings(path) == {"translator": "keyword"}


def test_test_endpoint_text_validated(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    assert c.post("/api/settings/test", json={"text": "a" * 501}).status_code == 422
    assert c.post("/api/settings/test", json={"text": "   "}).status_code == 422


def test_stub_service_gets_settings_routes(path):
    from test_api import StubService
    c = TestClient(api.create_app(StubService()))
    assert c.get("/api/settings").status_code == 200


# -- local AI app (LM Studio, Jan, llama.cpp) ----------------------------------------

def local_app_up(port=1234, models=("qwen2.5-7b-instruct",)):
    def handle(request):
        if request.url.port != port:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in models]})
        content = json.dumps({"feelings": [{"id": "thirst", "percent": 30}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.MockTransport(handle)


def test_local_presets_and_defaults_in_view(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    body = c.get("/api/settings").json()
    assert body["local_base_url"] == "" and body["local_model"] == ""
    names = [p["name"] for p in body["local_presets"]]
    assert names == ["LM Studio", "Jan", "llama.cpp"]
    assert all(p["url"].startswith("http://127.0.0.1:") for p in body["local_presets"])


def test_save_local_switches_live(path):
    c, svc = _app(path, local_app_up(port=1337), {"translator": "keyword"})
    body = c.post("/api/settings", json={"translator": "local",
                                         "local_base_url": "http://127.0.0.1:1337/v1"}).json()
    assert body["active"] == "qwen2.5-7b-instruct (local app)"
    assert st.load_settings(path)["local_base_url"] == "http://127.0.0.1:1337/v1"
    assert svc.talk("water please")["translation"]["source"] == "qwen2.5-7b-instruct (local app)"


def test_local_models_endpoint(path):
    c, _ = _app(path, local_app_up(models=("b", "a")), {"translator": "keyword"})
    assert c.get("/api/settings/local-models").json() == {
        "reachable": True, "models": ["a", "b"], "base_url": "http://127.0.0.1:1234/v1"}
    assert c.get("/api/settings/local-models", params={"base_url": "http://127.0.0.1:1337/v1"}).json() == {
        "reachable": False, "models": [], "base_url": "http://127.0.0.1:1337/v1"}


def test_local_models_nothing_running(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    assert c.get("/api/settings/local-models").json() == {"reachable": False, "models": [], "base_url": None}


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://192.168.1.5:1234/v1", "ftp://127.0.0.1/v1"])
def test_local_url_must_be_this_computer(path, url):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    assert c.post("/api/settings", json={"local_base_url": url}).status_code == 422
    assert c.get("/api/settings/local-models", params={"base_url": url}).status_code == 422
    assert st.load_settings(path) == {"translator": "keyword"}


# -- review fixes ----------------------------------------------------------------

def test_settings_post_refuses_cross_site_requests(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    raw = json.dumps({"translator": "ollama"})
    # a no-preflight request from another site: body without a JSON content type
    assert c.post("/api/settings", content=raw).status_code == 415
    assert c.post("/api/settings", content=raw, headers={"Content-Type": "text/plain"}).status_code == 415
    # JSON from a page on another origin
    assert c.post("/api/settings", json={"translator": "ollama"},
                  headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/settings/test", content="{}").status_code == 415
    assert st.load_settings(path) == {"translator": "keyword"}
    # the app's own page (same origin) still works
    ok = c.post("/api/settings", json={"translator": "ollama"}, headers={"Origin": "http://testserver"})
    assert ok.status_code == 200 and st.load_settings(path)["translator"] == "ollama"


def test_new_base_url_drops_the_saved_key(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword", "openai_base_url": "https://api.openai.com/v1",
                                       "openai_api_key": SECRET_OPENAI})
    body = c.post("/api/settings", json={"openai_base_url": "https://other.example/v1"}).json()
    assert body["openai_api_key_set"] is False
    assert "openai_api_key" not in st.load_settings(path)


def test_same_base_url_or_new_key_keeps_it(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword", "openai_base_url": "https://api.openai.com/v1",
                                       "openai_api_key": SECRET_OPENAI})
    c.post("/api/settings", json={"openai_base_url": "https://api.openai.com/v1", "openai_model": "m"})
    assert st.load_settings(path)["openai_api_key"] == SECRET_OPENAI
    c.post("/api/settings", json={"openai_base_url": "https://other.example/v1", "openai_api_key": "sk-new"})
    assert st.load_settings(path)["openai_api_key"] == "sk-new"


def test_overlapping_saves_end_with_the_last_one(path):
    import threading
    c, svc = _app(path, ollama_down(), {"translator": "keyword"})
    active = svc._translate
    order = []
    slow_build = active._build

    def build():
        order.append("start")
        t = slow_build()
        order.append("end")
        return t
    active._build = build
    ts = [threading.Thread(target=c.post, args=("/api/settings",), kwargs={"json": {"translator": t}})
          for t in ("ollama", "keyword", "ollama", "keyword")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert order == ["start", "end"] * 4  # builds never overlap
    assert active.current().backend == st.load_settings(path)["translator"]


def test_local_models_probes_once(path):
    calls = []
    up = local_app_up()

    def counting(request):
        calls.append(str(request.url))
        return up.handle_request(request)
    c, _ = _app(path, httpx.MockTransport(counting), {"translator": "keyword"})
    calls.clear()
    assert c.get("/api/settings/local-models").json()["models"] == ["qwen2.5-7b-instruct"]
    probed = [u for u in calls if u.endswith("/models")]
    assert len(probed) == len(set(probed))  # each app address asked once, not twice


def test_settings_test_endpoint_includes_feelings(path):
    c, _ = _app(path, ollama_down(), {"translator": "keyword"})
    body = c.post("/api/settings/test", json={}).json()
    assert body["feelings"] == [
        {"id": "sweet", "label": "Sweet craving", "percent": 50, "sends": "sugar · med"},
        {"id": "thirst", "label": "Thirst", "percent": 50, "sends": "water · med"}]


def test_settings_test_applies_floors(path):
    def handle(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.port != 11434:
            raise httpx.ConnectError("refused", request=request)
        content = json.dumps({"feelings": [{"id": "touch", "percent": 20}]})
        return httpx.Response(200, json={"message": {"content": content}})
    c, _ = _app(path, httpx.MockTransport(handle), {"translator": "ollama"})
    body = c.post("/api/settings/test", json={}).json()
    assert body["feelings"][0]["sends"] == "antenna_touch · high"
