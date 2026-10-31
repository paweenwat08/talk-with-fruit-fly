from conftest import with_feelings
import os
from types import SimpleNamespace

import pytest

from flybrain import translator
from flybrain.models import Channel, Config
from flybrain.translator import TranslatorUnavailable, normalize, translate


def _ch(cid):
    return Channel(
        id=cid, label=cid.title(), emoji="x", example="e", meaning=f"{cid} meaning",
        root_ids=[1], rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c",
    )


@pytest.fixture
def config():
    return with_feelings(Config(
        channels={"sugar": _ch("sugar"), "water": _ch("water"), "bitter": _ch("bitter")},
        behaviors={},
        disabled={"looming": "no neurons"},
    ))


class FakeClient:
    def __init__(self, *inputs):
        self.inputs = list(inputs)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        inp = self.inputs[min(len(self.calls) - 1, len(self.inputs) - 1)]
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=inp)])


def test_maps_to_channel(config):
    c = FakeClient({"feelings": [{"id": "sweet", "percent": 85}], "unmapped": None})
    plan = translate("sugar!", config, client=c)
    assert plan.channels == [("sugar", "high")]
    assert plan.unmapped is None
    assert c.calls[0]["tools"][0]["name"] == "report_stimuli"
    assert c.calls[0]["max_tokens"] == 500


def test_unknown_id_dropped_to_unmapped(config):
    c = FakeClient({"feelings": [{"id": "telepathy", "percent": 30}], "unmapped": None})
    plan = translate("hi", config, client=c)
    assert plan.channels == []
    assert plan.unmapped


def test_disabled_channel_dropped(config):
    plan = normalize({"feelings": [{"id": "fear", "percent": 85}], "unmapped": ""}, config)
    assert plan.channels == []
    assert plan.unmapped == "no sensory channel for this"


def test_dedupe_keeps_highest(config):
    raw = {"feelings": [{"id": "sweet", "percent": 30}, {"id": "sweet", "percent": 85},
                        {"id": "sweet", "percent": 55}], "unmapped": None}
    assert normalize(raw, config).channels == [("sugar", "high")]


def test_channels_override_unmapped(config):
    raw = {"feelings": [{"id": "thirst", "percent": 55}], "unmapped": "also something else"}
    plan = normalize(raw, config)
    assert plan.channels == [("water", "med")]
    assert plan.unmapped is None


def test_model_reason_kept_when_unmapped(config):
    plan = normalize({"feelings": [], "unmapped": "closest: sugar"}, config)
    assert plan.unmapped == "closest: sugar"


def test_retry_then_unmapped(config):
    c = FakeClient("not json", "still not")
    plan = translate("hi", config, client=c)
    assert len(c.calls) == 2
    assert plan.channels == []
    assert plan.unmapped


def test_retry_recovers(config):
    c = FakeClient({"feelings": [{"id": "sugar", "intensity": "bogus"}]},
                   {"feelings": [{"id": "sweet", "percent": 30}], "unmapped": None})
    assert translate("hi", config, client=c).channels == [("sugar", "low")]
    assert len(c.calls) == 2


@pytest.mark.parametrize("bad", [
    {"feelings": [{"id": 5, "intensity": "low"}], "unmapped": None},
    {"feelings": [{"id": "sweet", "percent": 30}], "unmapped": 7},
])
def test_non_string_fields_invalid_then_retry(config, bad):
    good = {"feelings": [{"id": "sweet", "percent": 30}], "unmapped": None}
    c = FakeClient(bad, good)
    assert translate("hi", config, client=c).channels == [("sugar", "low")]
    assert len(c.calls) == 2


def test_default_client_has_timeout_and_one_retry(config, monkeypatch):
    seen = {}

    class Stub(FakeClient):
        def __init__(self, **kw):
            seen.update(kw)
            super().__init__({"feelings": [], "unmapped": "x"})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(translator.anthropic, "Anthropic", Stub)
    translate("hi", config)
    assert seen == {"timeout": 20.0, "max_retries": 1}


def test_no_tool_use_block_is_invalid(config):
    class NoTool(FakeClient):
        def create(self, **kw):
            self.calls.append(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="hi")])
    c = NoTool()
    assert translate("hi", config, client=c).unmapped
    assert len(c.calls) == 2


def test_api_error_wrapped(config):
    import anthropic

    class Boom(FakeClient):
        def create(self, **kw):
            raise anthropic.APIConnectionError(request=None)
    with pytest.raises(TranslatorUnavailable):
        translate("hi", config, client=Boom())


def test_no_key_raises(config, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(TranslatorUnavailable):
        translate("hi", config)


LIVE_CASES = [
    ("here's some sugar water", {"sugar", "water"}),
    ("นี่น้ำตาล 🍬", {"sugar"}),
    ("yuck, bitter coffee", {"bitter"}),
    ("I'm blowing on your antenna", {"antenna_touch"}),
    ("a giant shadow is coming!", {"looming"}),
    ("have a drink of water", {"water"}),
    ("tastes sweet like honey", {"sugar"}),
    ("something is touching your feelers", {"antenna_touch"}),
    ("something touches your antenna", {"antenna_touch"}),
    ("how do you feel?", set()),
    ("what's your name?", set()),
]


@pytest.mark.live
@pytest.mark.parametrize("text,expected", LIVE_CASES)
def test_live_examples(text, expected):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    from pathlib import Path
    from flybrain.channels import load_config
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "channels.yaml"
    import pandas as pd  # noqa: F401
    cfg = load_config(cfg_path, _all_ids(cfg_path))
    plan = translate(text, cfg)
    got = {c for c, _ in plan.channels}
    if expected:
        assert expected <= got, (text, plan)
    else:
        assert plan.channels == [] and plan.unmapped, (text, plan)


def _all_ids(path):
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = {}
    for ch in data["channels"].values():
        for r in ch.get("root_ids", []):
            ids[r] = len(ids)
    return ids


def test_source_is_claude(config):
    c = FakeClient({"feelings": [{"id": "sweet", "percent": 85}], "unmapped": None})
    assert translate("sugar", config, client=c).source == "Claude"
    assert translate("hi", config, client=FakeClient("bad", "bad")).source == "Claude"



class RaisingClient:
    def __init__(self, exc):
        self.exc = exc
        self.messages = self

    def create(self, **kw):
        raise self.exc


def _anthropic_errors():
    import anthropic
    import httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return [
        (anthropic.APIStatusError("long body " * 50, response=httpx.Response(429, request=req), body=None),
         "Claude HTTP 429"),
        (anthropic.APITimeoutError(request=req), "Claude timed out"),
        (anthropic.APIConnectionError(request=req), "Claude not reachable"),
    ]


@pytest.mark.parametrize("exc,reason", _anthropic_errors())
def test_claude_errors_have_short_reasons(config, exc, reason):
    with pytest.raises(TranslatorUnavailable) as info:
        translate("hi", config, client=RaisingClient(exc))
    assert str(info.value) == reason


# -- feelings (feeling layer, part 1) ----------------------------------------------

def test_prompt_lists_feelings_with_meanings(config):
    prompt = translator._system_prompt(config)
    for f in config.feelings.values():
        assert f"{f.id} ({f.label}): {f.meaning}" in prompt
    schema = translator._tool(config)["input_schema"]
    item = schema["properties"]["feelings"]["items"]
    assert item["properties"]["id"]["enum"] == list(config.feelings)
    assert item["properties"]["percent"] == {"type": "integer", "minimum": 0, "maximum": 100}
    assert "channels" not in schema["properties"]


def test_normalize_feelings_to_channels(config):
    raw = {"feelings": [{"id": "thirst", "percent": 72}, {"id": "bad", "percent": 85}], "unmapped": None}
    plan = normalize(raw, config)
    assert plan.feelings == [("bad", 85), ("thirst", 72)]
    assert plan.channels == [("bitter", "low"), ("water", "high")]  # Bad sends only a little bitter
    assert plan.unmapped is None


def test_only_cant_feel_feelings_keep_unmapped_empty(config):
    plan = normalize({"feelings": [{"id": "hunger", "percent": 60}], "unmapped": None}, config)
    assert plan.feelings == [("hunger", 60)] and plan.channels == [] and plan.unmapped is None


def test_only_unknown_feelings_retries_then_no_channel(config):
    c = FakeClient({"feelings": [{"id": "guilt", "percent": 80}]})
    plan = translate("I feel guilty", config, client=c)
    assert plan.channels == [] and plan.feelings == []
    assert plan.unmapped == translator.NO_CHANNEL
    assert len(c.calls) == 2


def test_all_zero_feelings_keep_the_reason(config):
    plan = normalize({"feelings": [{"id": "sweet", "percent": 0}, {"id": "good", "percent": 0}],
                      "unmapped": "just a greeting"}, config)
    assert plan.feelings == [] and plan.unmapped == "just a greeting"


def test_prompt_asks_for_word(config):
    line = ("- For good and bad only, also give `word`: the single word from the message that carries "
            "that feeling, exactly as written.")
    assert line in translator._system_prompt(config)
    item = translator._tool(config)["input_schema"]["properties"]["feelings"]["items"]
    assert item["properties"]["word"] == {"type": "string"} and "word" not in item["required"]


def test_normalize_keeps_good_bad_words(config):
    plan = normalize({"feelings": [{"id": "bad", "percent": 85, "word": "die"}]}, config)
    assert plan.feeling_words == {"bad": "die"}
