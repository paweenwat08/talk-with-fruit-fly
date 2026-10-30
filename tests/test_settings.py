import json
import threading

import pytest

from flybrain import settings as st
from flybrain.models import StimulusPlan

SECRET = "sk-very-secret-123"


def test_load_missing_file_is_empty(tmp_path):
    assert st.load_settings(tmp_path / "none.json") == {}


def test_load_bad_json_is_empty(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json", encoding="utf-8")
    assert st.load_settings(p) == {}


def test_load_ignores_unknown_and_non_string(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"translator": "ollama", "evil": "x", "ollama_model": 3}), encoding="utf-8")
    assert st.load_settings(p) == {"translator": "ollama"}


def test_save_creates_file_and_merges(tmp_path):
    p = tmp_path / "sub" / "s.json"
    assert st.save_settings(p, {"translator": "keyword"}) == {"translator": "keyword"}
    out = st.save_settings(p, {"ollama_model": "llama3"})
    assert out == {"translator": "keyword", "ollama_model": "llama3"}
    assert json.loads(p.read_text(encoding="utf-8")) == out


def test_save_none_or_empty_deletes(tmp_path):
    p = tmp_path / "s.json"
    st.save_settings(p, {"translator": "keyword", "openai_api_key": SECRET, "ollama_model": "m"})
    out = st.save_settings(p, {"openai_api_key": None, "ollama_model": ""})
    assert out == {"translator": "keyword"}
    assert SECRET not in p.read_text(encoding="utf-8")


def test_save_is_atomic_no_temp_files_left(tmp_path):
    p = tmp_path / "s.json"
    for i in range(5):
        st.save_settings(p, {"ollama_model": f"m{i}"})
    assert [f.name for f in tmp_path.iterdir()] == ["s.json"]


def test_save_rejects_unknown_key(tmp_path):
    with pytest.raises(KeyError):
        st.save_settings(tmp_path / "s.json", {"bogus": "x"})


def test_settings_path_from_env(tmp_path):
    assert st.settings_path({"FLYBRAIN_SETTINGS": str(tmp_path / "x.json")}) == (tmp_path / "x.json").resolve()
    assert st.settings_path({}).name == ".env.flybrain.json"


def test_merged_env_file_overrides_env_and_env_fills_gaps():
    env = {"OLLAMA_MODEL": "env-model", "OLLAMA_HOST": "http://env:1", "PATH": "p"}
    merged = st.merged_env({"ollama_model": "file-model", "anthropic_api_key": SECRET}, env)
    assert merged["OLLAMA_MODEL"] == "file-model"
    assert merged["OLLAMA_HOST"] == "http://env:1"
    assert merged["ANTHROPIC_API_KEY"] == SECRET
    assert merged["PATH"] == "p"
    assert "ANTHROPIC_API_KEY" not in env  # the process env is never written


def test_public_view_sources_and_no_secrets():
    env = {"FLYBRAIN_OPENAI_API_KEY": SECRET, "OLLAMA_HOST": "http://env:1"}
    view = st.public_view({"translator": "ollama", "anthropic_api_key": SECRET + "2"}, env)
    assert SECRET not in json.dumps(view)
    assert view["translator"] == "ollama" and view["sources"]["translator"] == "file"
    assert view["ollama_host"] == "http://env:1" and view["sources"]["ollama_host"] == "env"
    assert view["ollama_model"] == "qwen3:8b" and view["sources"]["ollama_model"] == "default"
    assert view["openai_api_key_set"] is True and view["sources"]["openai_api_key"] == "env"
    assert view["anthropic_api_key_set"] is True and view["sources"]["anthropic_api_key"] == "file"
    assert "openai_api_key" not in view and "anthropic_api_key" not in view


def test_public_view_unset_keys():
    view = st.public_view({}, {})
    assert view["openai_api_key_set"] is False and view["anthropic_api_key_set"] is False
    assert view["sources"]["openai_api_key"] is None
    assert view["translator"] == "auto"


# -- ActiveTranslator ----------------------------------------------------------

def _fake(label):
    def t(text, config):
        return StimulusPlan([], "x", source=label)
    t.backend = label
    t.label = label
    return t


def test_active_builds_lazily_and_rebuilds():
    labels = iter(["one", "two"])
    built = []

    def build():
        built.append(1)
        return _fake(next(labels))
    a = st.ActiveTranslator(build)
    assert built == []
    assert a("hi", None).source == "one" and a.label == "one"
    a.rebuild()
    assert a("hi", None).source == "two" and a.label == "two"
    assert len(built) == 2


def test_active_concurrent_calls_and_rebuild():
    a = st.ActiveTranslator(lambda: _fake("x"))
    errors = []

    def call():
        try:
            for _ in range(200):
                assert a("hi", None).source == "x"
        except Exception as e:  # pragma: no cover
            errors.append(e)
    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(50):
        a.rebuild()
    for t in threads:
        t.join()
    assert errors == []
