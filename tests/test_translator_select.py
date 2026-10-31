from conftest import with_feelings
import json

import httpx
import pytest

from flybrain import translator
from flybrain.models import Channel, Config, StimulusPlan
from flybrain.translator import TranslatorUnavailable
from flybrain.translators import make_translator


def _ch(cid, en):
    return Channel(id=cid, label=cid, emoji="x", example="e", meaning="m", root_ids=[1],
                   rates_hz={"low": 50.0, "med": 100.0, "high": 200.0}, citation="c",
                   keywords={"en": en, "th": []})


@pytest.fixture
def config():
    return with_feelings(Config(channels={"sugar": _ch("sugar", ["sugar"]), "water": _ch("water", ["water"])},
                                behaviors={}, disabled={}))


OPENAI = {"FLYBRAIN_OPENAI_BASE_URL": "https://x.test/v1", "FLYBRAIN_OPENAI_API_KEY": "k",
          "FLYBRAIN_OPENAI_MODEL": "m"}


def ollama_up(models=("qwen3:8b",), chat=None):
    def handle(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in models]})
        content = chat or json.dumps({"feelings": [{"id": "thirst", "percent": 85}]})
        return httpx.Response(200, json={"message": {"content": content}})
    return httpx.MockTransport(handle)


def ollama_down():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    return httpx.MockTransport(refuse)


# -- auto order -------------------------------------------------------------

def test_auto_prefers_claude(config):
    assert make_translator({"ANTHROPIC_API_KEY": "sk"}, transport=ollama_up()).backend == "claude"


def test_auto_ollama_when_up_and_model_listed(config):
    t = make_translator({}, transport=ollama_up())
    assert t.backend == "ollama"
    plan = t("sugar", config)
    assert plan.channels == [("water", "high")] and plan.source == "qwen3:8b (local, Ollama)"


def test_auto_skips_ollama_without_model(config):
    assert make_translator({}, transport=ollama_up(models=("llama3:latest",))).backend == "keyword"


def test_auto_model_latest_tag_matches(config):
    t = make_translator({"OLLAMA_MODEL": "llama3"}, transport=ollama_up(models=("llama3:latest",)))
    assert t.backend == "ollama"


def test_auto_openai_when_ollama_down(config):
    assert make_translator(OPENAI, transport=ollama_down()).backend == "openai"


def test_auto_keyword_last(config):
    t = make_translator({}, transport=ollama_down())
    assert t.backend == "keyword"
    plan = t("sugar water", config)
    assert sorted(plan.channels) == [("sugar", "med"), ("water", "med")]
    assert plan.source == "keywords · fixed strength"


def test_auto_is_explicit_default(config):
    assert make_translator({"FLYBRAIN_TRANSLATOR": "auto"}, transport=ollama_down()).backend == "keyword"


# -- forcing ----------------------------------------------------------------

@pytest.mark.parametrize("name", ["claude", "ollama", "openai", "keyword"])
def test_explicit_forces(name):
    env = {"FLYBRAIN_TRANSLATOR": name.upper() if name == "keyword" else name}
    assert make_translator(env, transport=ollama_down()).backend == name


def test_unknown_value_raises():
    with pytest.raises(ValueError, match="FLYBRAIN_TRANSLATOR"):
        make_translator({"FLYBRAIN_TRANSLATOR": "gpt5"}, transport=ollama_down())


def test_claude_backend_uses_translator(monkeypatch, config):
    seen = {}

    def fake(text, cfg, client=None, env=None):
        seen["client"] = client
        return StimulusPlan([("sugar", "low")], None, source="Claude")
    monkeypatch.setattr(translator, "translate", fake)
    plan = make_translator({"ANTHROPIC_API_KEY": "sk"}, transport=ollama_down())("x", config)
    assert plan.source == "Claude" and seen["client"] is not None


# -- per-message fallback ---------------------------------------------------

def test_fallback_when_ollama_goes_down(config):
    t = make_translator({"FLYBRAIN_TRANSLATOR": "ollama"}, transport=ollama_down())
    plan = t("sugar", config)
    assert plan.channels == [("sugar", "med")]
    assert plan.source.startswith("keywords · fixed strength (fallback: ")
    assert "Ollama" in plan.source and plan.source.endswith(")")


def test_fallback_claude_without_key(config):
    plan = make_translator({"FLYBRAIN_TRANSLATOR": "claude"}, transport=ollama_down())("water", config)
    assert plan.channels == [("water", "med")]
    assert plan.source == "keywords · fixed strength (fallback: ANTHROPIC_API_KEY is not set)"


def test_fallback_on_any_unavailable(monkeypatch, config):
    def boom(text, cfg, client=None, env=None):
        raise TranslatorUnavailable("rate limited")
    monkeypatch.setattr(translator, "translate", boom)
    plan = make_translator({"ANTHROPIC_API_KEY": "sk"}, transport=ollama_down())("hello", config)
    assert plan.channels == [] and plan.source == "keywords · fixed strength (fallback: rate limited)"



def test_fallback_reason_capped(monkeypatch, config):
    def boom(text, cfg, client=None, env=None):
        raise TranslatorUnavailable("x" * 300)
    monkeypatch.setattr(translator, "translate", boom)
    plan = make_translator({"ANTHROPIC_API_KEY": "sk"}, transport=ollama_down())("sugar", config)
    reason = plan.source[len("keywords · fixed strength (fallback: "):-1]
    assert plan.source.startswith("keywords · fixed strength (fallback: ") and len(reason) <= 80
    assert plan.channels == [("sugar", "med")]


def test_any_backend_exception_falls_back(monkeypatch, config):
    def boom(text, cfg, client=None, env=None):
        raise ValueError("bug in backend")
    monkeypatch.setattr(translator, "translate", boom)
    plan = make_translator({"ANTHROPIC_API_KEY": "sk"}, transport=ollama_down())("water", config)
    assert plan.channels == [("water", "med")]
    assert plan.source == "keywords · fixed strength (fallback: translator error)"


def test_default_ollama_host_is_ipv4():
    from flybrain.translators import ollama
    assert ollama.host({}) == "http://127.0.0.1:11434"


def test_probe_has_overall_deadline():
    import time
    from flybrain.translators import ollama

    def slow(request):
        time.sleep(1.5)
        return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
    start = time.perf_counter()
    assert ollama.available({}, httpx.MockTransport(slow), timeout=0.3) is False
    assert time.perf_counter() - start < 1.0


# -- display labels and env-only keys (settings panel) ---------------------------

@pytest.mark.parametrize("env,label", [
    ({"FLYBRAIN_TRANSLATOR": "keyword"}, "keywords"),
    ({"FLYBRAIN_TRANSLATOR": "ollama", "OLLAMA_MODEL": "llama3"}, "llama3 (local, Ollama)"),
    ({"FLYBRAIN_TRANSLATOR": "openai", **OPENAI}, "m (OpenAI-compatible API)"),
    ({"FLYBRAIN_TRANSLATOR": "claude", "FLYBRAIN_MODEL": "claude-x"}, "Claude (claude-x)"),
    ({"FLYBRAIN_TRANSLATOR": "claude"}, "Claude (claude-opus-5-5)"),
])
def test_label(env, label):
    assert make_translator(env, transport=ollama_down()).label == label


def test_claude_uses_key_and_model_from_env_not_process(config, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    seen = {}

    class Client:
        def __init__(self, **kw):
            seen["init"] = kw
            self.messages = self

        def create(self, **kw):
            seen["model"] = kw["model"]
            from types import SimpleNamespace
            return SimpleNamespace(content=[SimpleNamespace(
                type="tool_use", input={"feelings": [{"id": "sweet", "percent": 30}]})])
    monkeypatch.setattr(translator.anthropic, "Anthropic", Client)
    t = make_translator({"FLYBRAIN_TRANSLATOR": "claude", "ANTHROPIC_API_KEY": "sk-env",
                         "FLYBRAIN_MODEL": "claude-x"}, transport=ollama_down())
    assert t("sugar", config).channels == [("sugar", "low")]
    assert seen["init"]["api_key"] == "sk-env" and seen["model"] == "claude-x"
