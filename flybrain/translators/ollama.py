"""Local LLM via Ollama (https://ollama.com): POST /api/chat with the feelings schema as `format`."""
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

import httpx

from flybrain.models import Config, StimulusPlan

from . import _llm

# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and costs ~2 s per connection.
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
TIMEOUT_S = 60.0


def host(env) -> str:
    h = (env.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
    return h if "://" in h else f"http://{h}"


def model(env) -> str:
    return env.get("OLLAMA_MODEL") or DEFAULT_MODEL


def available(env=None, transport=None, timeout: float = 2.0) -> bool:
    """True if Ollama answers GET /api/tags within `timeout` seconds overall and lists the model."""
    env = os.environ if env is None else env
    reachable, names = list_models(env, transport, timeout)
    m = model(env)
    return reachable and (m in names or f"{m}:latest" in names)


def list_models(env=None, transport=None, timeout: float = 2.0) -> tuple[bool, list[str]]:
    """(reachable, sorted model names) from GET /api/tags, within `timeout` seconds overall."""
    env = os.environ if env is None else env
    pool = ThreadPoolExecutor(1)
    try:
        return pool.submit(_tags, env, transport, timeout).result(timeout=timeout)
    except FuturesTimeout:
        return False, []
    finally:
        pool.shutdown(wait=False)


def _tags(env, transport, timeout: float) -> tuple[bool, list[str]]:
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            resp = client.get(f"{host(env)}/api/tags")
            resp.raise_for_status()
            names = {m.get("name") for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return False, []
    return True, sorted(n for n in names if isinstance(n, str))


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
            data = _llm.post(client, f"{host(env)}/api/chat", body, "Ollama",
                             not_found=f"Ollama model {m} not found (ollama pull {m})")
            return _llm.dig(data, "message", "content")
        return _llm.run(fetch, config, f"{m} (local, Ollama)")
