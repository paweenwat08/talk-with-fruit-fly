from conftest import with_feelings
import json

import httpx
import pytest

from flybrain.models import Channel, Config
from flybrain.translator import NO_CHANNEL, TranslatorUnavailable
from flybrain.translators import openai_compat


def _ch(cid):
    return Channel(id=cid, label=cid.title(), emoji="x", example="e", meaning=f"{cid} meaning",
                   root_ids=[1], rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c")


@pytest.fixture
def config():
    return with_feelings(Config(channels={"sugar": _ch("sugar"), "water": _ch("water")}, behaviors={}, disabled={}))


ENV = {"FLYBRAIN_OPENAI_BASE_URL": "https://api.example.test/v1/", "FLYBRAIN_OPENAI_API_KEY": "sk-test",
       "FLYBRAIN_OPENAI_MODEL": "gpt-test"}


class Fake:
    def __init__(self, *contents, status=200):
        self.contents = list(contents)
        self.status = status
        self.requests = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        self.requests.append(request)
        content = self.contents[min(len(self.requests) - 1, len(self.contents) - 1)]
        return httpx.Response(self.status, json={"choices": [{"message": {"content": content}}]})


def test_valid_reply_and_request(config):
    f = Fake(json.dumps({"feelings": [{"id": "sweet", "percent": 30}], "unmapped": None}))
    plan = openai_compat.translate("a bit of sugar", config, env=ENV, transport=f.transport)
    assert plan.channels == [("sugar", "low")]
    assert plan.source == "gpt-test (OpenAI-compatible API)"
    req = f.requests[0]
    assert str(req.url) == "https://api.example.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body["model"] == "gpt-test" and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert "feelings" in body["messages"][0]["content"] and "unmapped" in body["messages"][0]["content"]


def test_invalid_then_unmapped(config):
    f = Fake("nope", "still nope")
    plan = openai_compat.translate("x", config, env=ENV, transport=f.transport)
    assert len(f.requests) == 2 and plan.unmapped == NO_CHANNEL and plan.channels == []


def test_invented_channel_dropped(config):
    f = Fake(json.dumps({"feelings": [{"id": "magic", "percent": 55}, {"id": "thirst", "percent": 55}]}))
    assert openai_compat.translate("x", config, env=ENV, transport=f.transport).channels == [("water", "med")]


@pytest.mark.parametrize("missing", list(ENV))
def test_missing_setting_unavailable(config, missing):
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(TranslatorUnavailable, match=missing):
        openai_compat.translate("x", config, env=env, transport=Fake("{}").transport)


def test_http_error_unavailable(config):
    with pytest.raises(TranslatorUnavailable, match="401"):
        openai_compat.translate("x", config, env=ENV, transport=Fake("{}", status=401).transport)


def test_connection_error_unavailable(config):
    def refuse(request):
        raise httpx.ConnectTimeout("slow", request=request)
    with pytest.raises(TranslatorUnavailable):
        openai_compat.translate("x", config, env=ENV, transport=httpx.MockTransport(refuse))



@pytest.mark.parametrize("wrap", [
    "<think>sugar? maybe {not this}</think>\n{payload}",
    "```json\n{payload}\n```",
    "Sure! Here it is: {payload} Hope that helps.",
])
def test_reasoning_and_fences_stripped(config, wrap):
    payload = json.dumps({"feelings": [{"id": "thirst", "percent": 85}], "unmapped": None})
    f = Fake(wrap.replace("{payload}", payload))
    plan = openai_compat.translate("x", config, env=ENV, transport=f.transport)
    assert plan.channels == [("water", "high")] and len(f.requests) == 1


def test_reply_instruction_asks_for_feelings(config):
    from flybrain.translators import openai_compat
    assert '"feelings"' in openai_compat.HOW and '"percent"' in openai_compat.HOW
    assert "channel" not in openai_compat.HOW and "intensity" not in openai_compat.HOW
