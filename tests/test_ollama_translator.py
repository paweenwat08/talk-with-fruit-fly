from conftest import with_feelings
import json

import httpx
import pytest

from flybrain.models import Channel, Config
from flybrain.translator import NO_CHANNEL, TranslatorUnavailable
from flybrain.translators import ollama


def _ch(cid):
    return Channel(id=cid, label=cid.title(), emoji="x", example="e", meaning=f"{cid} meaning",
                   root_ids=[1], rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c")


@pytest.fixture
def config():
    return with_feelings(Config(channels={"sugar": _ch("sugar"), "water": _ch("water"), "bitter": _ch("bitter")},
                                behaviors={}, disabled={}))


class Fake:
    """httpx MockTransport answering /api/chat with the queued message contents."""

    def __init__(self, *contents, status=200):
        self.contents = list(contents)
        self.status = status
        self.requests = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        self.requests.append(request)
        content = self.contents[min(len(self.requests) - 1, len(self.contents) - 1)]
        return httpx.Response(self.status, json={"message": {"role": "assistant", "content": content}})

    def body(self, n=0):
        return json.loads(self.requests[n].content)


ENV = {}


def test_valid_reply(config):
    f = Fake(json.dumps({"feelings": [{"id": "sweet", "percent": 85}], "unmapped": None}))
    plan = ollama.translate("sugar!", config, env=ENV, transport=f.transport)
    assert plan.channels == [("sugar", "high")] and plan.unmapped is None
    assert plan.source == "qwen3:8b (local, Ollama)"
    assert str(f.requests[0].url) == "http://127.0.0.1:11434/api/chat"


def test_request_body(config):
    f = Fake(json.dumps({"feelings": [], "unmapped": "nothing"}))
    ollama.translate("hi", config, env=ENV, transport=f.transport)
    body = f.body()
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {"temperature": 0}
    assert body["model"] == "qwen3:8b"
    assert body["format"]["properties"]["feelings"]["items"]["properties"]["id"]["enum"] == ["sweet", "thirst", "disgust", "good", "bad", "hunger"]
    system, user = body["messages"]
    assert system["role"] == "system" and "Respond only with JSON matching the schema" in system["content"]
    assert "tool" not in system["content"]
    assert user == {"role": "user", "content": "hi"}


def test_env_host_and_model(config):
    f = Fake(json.dumps({"feelings": [{"id": "thirst", "percent": 30}]}))
    plan = ollama.translate("w", config, env={"OLLAMA_HOST": "127.0.0.1:9999", "OLLAMA_MODEL": "llama3.2"},
                            transport=f.transport)
    assert str(f.requests[0].url) == "http://127.0.0.1:9999/api/chat"
    assert f.body()["model"] == "llama3.2"
    assert plan.source == "llama3.2 (local, Ollama)"


def test_invalid_json_retries_then_unmapped(config):
    f = Fake("not json", '{"feelings": "nope"}')
    plan = ollama.translate("x", config, env=ENV, transport=f.transport)
    assert len(f.requests) == 2
    assert plan.channels == [] and plan.unmapped == NO_CHANNEL
    assert plan.source == "qwen3:8b (local, Ollama)"


def test_retry_succeeds_second_time(config):
    f = Fake("garbage", json.dumps({"feelings": [{"id": "thirst", "percent": 55}]}))
    assert ollama.translate("x", config, env=ENV, transport=f.transport).channels == [("water", "med")]


def test_invented_channel_dropped(config):
    f = Fake(json.dumps({"feelings": [{"id": "telepathy", "percent": 85}], "unmapped": None}))
    plan = ollama.translate("x", config, env=ENV, transport=f.transport)
    assert plan.channels == [] and plan.unmapped == NO_CHANNEL


def test_connection_error_unavailable(config):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    with pytest.raises(TranslatorUnavailable, match="Ollama"):
        ollama.translate("x", config, env=ENV, transport=httpx.MockTransport(refuse))


def test_http_error_unavailable(config):
    f = Fake("{}", status=500)
    with pytest.raises(TranslatorUnavailable, match="500"):
        ollama.translate("x", config, env=ENV, transport=f.transport)



def test_model_not_found_reason(config):
    with pytest.raises(TranslatorUnavailable) as info:
        ollama.translate("x", config, env={"OLLAMA_MODEL": "tiny"}, transport=Fake("{}", status=404).transport)
    assert str(info.value) == "Ollama model tiny not found (ollama pull tiny)"


def test_list_models_reachable_and_sorted():
    from flybrain.translators import ollama

    def handle(request):
        return httpx.Response(200, json={"models": [{"name": "b:1"}, {"name": "a:2"}, {"bad": 1}]})
    assert ollama.list_models({}, transport=httpx.MockTransport(handle)) == (True, ["a:2", "b:1"])


def test_list_models_unreachable():
    from flybrain.translators import ollama

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    assert ollama.list_models({}, transport=httpx.MockTransport(refuse)) == (False, [])
