"""Pick the message translator once at startup (FLYBRAIN_TRANSLATOR), fall back per message.

auto (default): Claude if ANTHROPIC_API_KEY is set, else Ollama if it answers within 2 s with the
model, else an OpenAI-compatible API if its three settings are set, else keywords. Whatever runs,
a TranslatorUnavailable for one message falls back to keywords for that message."""
import dataclasses
import logging
import os

import anthropic

from flybrain import translator
from flybrain.translator import TranslatorUnavailable

from . import keyword, ollama, openai_compat

BACKENDS = ("claude", "ollama", "openai", "keyword")
MAX_REASON = 80
log = logging.getLogger(__name__)


def _detect(env, transport) -> str:
    if env.get("ANTHROPIC_API_KEY"):
        return "claude"
    if ollama.available(env, transport):
        return "ollama"
    if openai_compat.configured(env):
        return "openai"
    return "keyword"


def _backend(name: str, env, transport):
    if name == "claude":
        key = env.get("ANTHROPIC_API_KEY")
        client = anthropic.Anthropic(api_key=key, timeout=20.0, max_retries=1) if key else None

        def claude(text, config):
            if client is None:
                raise TranslatorUnavailable("ANTHROPIC_API_KEY is not set")
            return translator.translate(text, config, client=client, env=env)
        return claude
    if name == "ollama":
        return lambda text, config: ollama.translate(text, config, env=env, transport=transport)
    if name == "openai":
        return lambda text, config: openai_compat.translate(text, config, env=env, transport=transport)
    return keyword.translate


def label(name: str, env) -> str:
    """What the page shows as the active translator (matches the plans' `source`)."""
    if name == "claude":
        return f"{translator.SOURCE} ({translator.model_name(env)})"
    if name == "ollama":
        return f"{ollama.model(env)} (local, Ollama)"
    if name == "openai":
        return f"{env.get('FLYBRAIN_OPENAI_MODEL') or '?'} (OpenAI-compatible API)"
    return keyword.SOURCE


def make_translator(env=None, transport=None):
    """callable(text, config) -> StimulusPlan; `.backend` names the backend chosen, `.label` how
    the page shows it."""
    env = os.environ if env is None else env
    choice = (env.get("FLYBRAIN_TRANSLATOR") or "auto").strip().lower()
    if choice == "auto":
        name = _detect(env, transport)
    elif choice in BACKENDS:
        name = choice
    else:
        raise ValueError(f"FLYBRAIN_TRANSLATOR must be auto or one of {BACKENDS}, got {choice!r}")
    backend = _backend(name, env, transport)
    log.info("message translator: %s (FLYBRAIN_TRANSLATOR=%s)", name, choice)

    def translate(text, config):
        try:
            return backend(text, config)
        except TranslatorUnavailable as e:
            log.warning("translator %s unavailable, using keywords: %s", name, e)
            reason = str(e) or "unavailable"
        except Exception:
            log.exception("translator %s failed, using keywords", name)
            reason = "translator error"
        if len(reason) > MAX_REASON:
            reason = reason[:MAX_REASON - 1] + "…"
        return dataclasses.replace(keyword.translate(text, config),
                                   source=f"{keyword.SOURCE} (fallback: {reason})")
    translate.backend = name
    translate.label = label(name, env)
    return translate
