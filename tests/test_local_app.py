import json

import httpx
import pytest

from flybrain.models import Channel, Config
from flybrain.translator import NO_CHANNEL, TranslatorUnavailable
from flybrain.translators import local_app, make_translator


def _ch(cid):
    return Channel(id=cid, label=cid.title(), emoji="x", example="e", meaning=f"{cid} meaning",
                   root_ids=[1], rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c",
                   keywords={"en": [cid], "th": []})


@pytest.fixture
def config():
    return Config(channels={"sugar": _ch("sugar"), "water": _ch("water")}, behaviors={}, disabled={})


REPLY = json.dumps({"channels": [{"id": "sugar", "intensity": "low"}], "unmapped": None})


class App:
    """A fake local app (LM Studio-like) answering only on `port`."""

    def __init__(self, port=1234, models=("qwen2.5-7b-instruct",), reply=REPLY, reject_schema=False):
        self.port, self.models, self.reply, self.reject_schema = port, models, reply, reject_schema
        self.requests = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        if request.url.port != self.port:
            raise httpx.ConnectError("refused", request=request)
        self.requests.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in self.models]})
        body = json.loads(request.content)
        if self.reject_schema and "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        return httpx.Response(200, json={"choices": [{"message": {"content": self.reply}}]})

    def chats(self):
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith("/chat/completions")]


def nothing_running():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    return httpx.MockTransport(refuse)


# -- finding the app and its models --------------------------------------------

def test_is_local():
    assert local_app.is_local("http://127.0.0.1:1234/v1")
    assert local_app.is_local("http://localhost:1337/v1")
    assert local_app.is_local("http://[::1]:8080/v1")
    assert not local_app.is_local("https://api.openai.com/v1")
    assert not local_app.is_local("http://192.168.1.5:1234/v1")
    assert not local_app.is_local("not a url")


def test_list_models():
    app = App(models=("b-model", "a-model"))
    assert local_app.list_models("http://127.0.0.1:1234/v1", app.transport) == (True, ["a-model", "b-model"])
    assert local_app.list_models("http://127.0.0.1:1337/v1", app.transport) == (False, [])


def test_list_models_refuses_remote_url():
    app = App()
    assert local_app.list_models("https://api.openai.com/v1", app.transport) == (False, [])
    assert app.requests == []


def test_discover_finds_preset_and_first_model():
    app = App(port=1337, models=("jan-model",))
    assert local_app.discover({}, app.transport) == ("http://127.0.0.1:1337/v1", "jan-model")


def test_discover_uses_saved_url_and_model():
    app = App(port=9000, models=("x", "y"))
    env = {"FLYBRAIN_LOCAL_BASE_URL": "http://127.0.0.1:9000/v1", "FLYBRAIN_LOCAL_MODEL": "y"}
    assert local_app.discover(env, app.transport) == ("http://127.0.0.1:9000/v1", "y")


def test_discover_none_when_nothing_running_or_no_model():
    assert local_app.discover({}, nothing_running()) is None
    assert local_app.discover({}, App(models=()).transport) is None


def test_discover_has_overall_deadline():
    import time

    def slow(request):
        time.sleep(1.5)
        return httpx.Response(200, json={"data": [{"id": "m"}]})
    start = time.perf_counter()
    assert local_app.discover({}, httpx.MockTransport(slow), timeout=0.3) is None
    assert time.perf_counter() - start < 1.0


# -- translating ------------------------------------------------------------------

def test_translate_with_schema_and_no_key(config):
    app = App()
    plan = local_app.translate("a bit of sugar", config, env={}, transport=app.transport)
    assert plan.channels == [("sugar", "low")]
    assert plan.source == "qwen2.5-7b-instruct (local app)"
    chat = app.chats()[0]
    assert chat["model"] == "qwen2.5-7b-instruct"
    assert chat["response_format"]["type"] == "json_schema"
    req = [r for r in app.requests if r.url.path.endswith("/chat/completions")][0]
    assert "authorization" not in req.headers
    assert str(req.url) == "http://127.0.0.1:1234/v1/chat/completions"


def test_translate_retries_without_schema_when_rejected(config):
    app = App(reject_schema=True)
    plan = local_app.translate("sugar", config, env={}, transport=app.transport)
    assert plan.channels == [("sugar", "low")]
    assert ["response_format" in c for c in app.chats()] == [True, False]


def test_translate_invalid_twice_is_unmapped(config):
    app = App(reply="not json")
    plan = local_app.translate("sugar", config, env={}, transport=app.transport)
    assert plan.channels == [] and plan.unmapped == NO_CHANNEL


def test_translate_unavailable_when_nothing_running(config):
    with pytest.raises(TranslatorUnavailable, match="local AI app"):
        local_app.translate("sugar", config, env={}, transport=nothing_running())


def test_translate_refuses_remote_url(config):
    app = App()
    with pytest.raises(TranslatorUnavailable, match="this computer"):
        local_app.translate("sugar", config, env={"FLYBRAIN_LOCAL_BASE_URL": "https://api.openai.com/v1"},
                            transport=app.transport)
    assert app.requests == []


# -- selection ----------------------------------------------------------------------

def test_auto_picks_local_app_when_ollama_missing(config):
    app = App()
    t = make_translator({}, transport=app.transport)
    assert t.backend == "local"
    assert t.label == "qwen2.5-7b-instruct (local app)"
    assert t("sugar", config).channels == [("sugar", "low")]


def test_auto_keyword_when_nothing_running():
    assert make_translator({}, transport=nothing_running()).backend == "keyword"


def test_explicit_local_falls_back_to_keywords_until_app_runs(config):
    t = make_translator({"FLYBRAIN_TRANSLATOR": "local"}, transport=nothing_running())
    assert t.backend == "local" and t.label == "local AI app (not found)"
    plan = t("sugar", config)
    assert plan.channels == [("sugar", "med")] and plan.source.startswith("keywords (fallback:")
