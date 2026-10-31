"""Shared plumbing for the JSON-over-HTTP LLM backends (Ollama, OpenAI-compatible)."""
import dataclasses
import json
import re
from typing import Callable

import httpx

from flybrain.models import Config, StimulusPlan
from flybrain.translator import NO_CHANNEL, TranslatorUnavailable, _system_prompt, _tool, _valid, normalize


def json_prompt(config: Config, how: str) -> str:
    """Claude's system prompt with the last rule ("respond by calling the tool") swapped for `how`."""
    head, _, last = _system_prompt(config).rpartition("\n")
    assert last.startswith("- Respond only by calling"), last
    return f"{head}\n- {how}"


def schema(config: Config) -> dict:
    return _tool(config)["input_schema"]


def post(client: httpx.Client, url: str, body: dict, label: str, headers=None,
         not_found: str | None = None) -> dict:
    """POST JSON; transport/HTTP failures become TranslatorUnavailable, a non-JSON body becomes {}."""
    try:
        resp = client.post(url, json=body, headers=headers)
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        if not_found and e.response.status_code == 404:
            raise TranslatorUnavailable(not_found) from e
        raise TranslatorUnavailable(f"{label} HTTP {e.response.status_code}") from e
    except httpx.TimeoutException as e:
        raise TranslatorUnavailable(f"{label} timed out") from e
    except httpx.HTTPError as e:
        raise TranslatorUnavailable(f"{label} not reachable at {url.rsplit('/', 2)[0]}") from e
    try:
        return resp.json()
    except ValueError:
        return {}


def extract_json(text: str | None) -> str | None:
    """Drop <think>...</think> reasoning and keep the outermost {...} (strips ``` fences and chatter)."""
    if not isinstance(text, str):
        return text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text


def dig(data, *path):
    for key in path:
        try:
            data = data[key]
        except (KeyError, IndexError, TypeError):
            return None
    return data


def run(fetch: Callable[[], str | None], config: Config, source: str) -> StimulusPlan:
    """Ask twice for valid JSON; anything invalid twice is 'no sensory channel'."""
    for _ in range(2):
        try:
            raw = json.loads(fetch() or "")
        except (TypeError, ValueError):
            raw = None
        if _valid(raw, config):
            return dataclasses.replace(normalize(raw, config), source=source)
    return StimulusPlan(channels=[], unmapped=NO_CHANNEL, source=source)
