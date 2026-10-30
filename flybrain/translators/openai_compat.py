"""Any OpenAI-compatible chat-completions API (OpenAI, Groq, OpenRouter, LM Studio, vLLM, ...)."""
import os

import httpx

from flybrain.models import Config, StimulusPlan
from flybrain.translator import TranslatorUnavailable

from . import _llm

SETTINGS = ("FLYBRAIN_OPENAI_BASE_URL", "FLYBRAIN_OPENAI_API_KEY", "FLYBRAIN_OPENAI_MODEL")
TIMEOUT_S = 30.0
HOW = ('Respond only with a JSON object with keys "channels" (a list of {"id": <channel id>, '
       '"intensity": "low"|"med"|"high"}) and "unmapped" (a short string, or null).')


def configured(env) -> bool:
    return all(env.get(k) for k in SETTINGS)


def translate(text: str, config: Config, env=None, transport=None) -> StimulusPlan:
    env = os.environ if env is None else env
    missing = [k for k in SETTINGS if not env.get(k)]
    if missing:
        raise TranslatorUnavailable(f"{', '.join(missing)} not set")
    base, key, m = (env[k] for k in SETTINGS)
    body = {
        "model": m,
        "messages": [{"role": "system", "content": _llm.json_prompt(config, HOW)},
                     {"role": "user", "content": text}],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(transport=transport, timeout=TIMEOUT_S) as client:
        def fetch():
            data = _llm.post(client, f"{base.rstrip('/')}/chat/completions", body, "OpenAI-compatible API", headers)
            return _llm.extract_json(_llm.dig(data, "choices", 0, "message", "content"))
        return _llm.run(fetch, config, f"{m} (OpenAI-compatible API)")
