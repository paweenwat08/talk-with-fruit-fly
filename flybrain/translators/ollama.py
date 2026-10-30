"""Local LLM via Ollama (https://ollama.com): POST /api/chat with the channel schema as `format`."""
import os

import httpx

from flybrain.models import Config, StimulusPlan

from . import _llm

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:8b"
TIMEOUT_S = 60.0


def host(env) -> str:
    h = (env.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
    return h if "://" in h else f"http://{h}"


def model(env) -> str:
    return env.get("OLLAMA_MODEL") or DEFAULT_MODEL


def available(env=None, transport=None, timeout: float = 2.0) -> bool:
    """True if Ollama answers GET /api/tags within `timeout` and lists the model."""
    env = os.environ if env is None else env
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            resp = client.get(f"{host(env)}/api/tags")
            resp.raise_for_status()
            names = {m.get("name") for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return False
    m = model(env)
    return m in names or f"{m}:latest" in names


def translate(text: str, config: Config, env=None, transport=None) -> StimulusPlan:
    env = os.environ if env is None else env
    m = model(env)
    body = {
        "model": m,
        "messages": [
            {"role": "system", "content": _llm.json_prompt(config, "Respond only with JSON matching the schema.")},
            {"role": "user", "content": text},
        ],
        "format": _llm.schema(config),
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    with httpx.Client(transport=transport, timeout=TIMEOUT_S) as client:
        def fetch():
            return _llm.dig(_llm.post(client, f"{host(env)}/api/chat", body, "Ollama"), "message", "content")
        return _llm.run(fetch, config, f"{m} (local, Ollama)")
