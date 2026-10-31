"""Claude stimulus translator: free text -> StimulusPlan. Never sees simulation results."""
import dataclasses
import logging
import os

import anthropic

from . import feelings
from .models import Config, StimulusPlan

INTENSITIES = {"low": 0, "med": 1, "high": 2}
NO_CHANNEL = "no sensory channel for this"
TOOL_NAME = "report_stimuli"
SOURCE = "Claude"
log = logging.getLogger(__name__)


class TranslatorUnavailable(Exception):
    """No API key, or the Claude API / connection failed."""


def _system_prompt(config: Config) -> str:
    lines = [f"- {f.id} ({f.label}): {f.meaning}" for f in config.feelings.values()]
    return (
        "You read a person's message to a fruit fly and name the feelings it expresses, so they can "
        "be turned into what a fly can physically sense. The message may be in any language.\n\n"
        "Available feelings:\n" + "\n".join(lines) + "\n\n"
        "Rules:\n"
        "- Use only the feelings listed above; never invent one.\n"
        "- Give each feeling you use a percent from 0 to 100 for how strongly the message expresses "
        "it; leave out feelings it doesn't express.\n"
        "- For good and bad only, also give `word`: the single word from the message that carries "
        "that feeling, exactly as written.\n"
        "- If none of the feelings apply, return no feelings and set `unmapped` to a short reason.\n"
        "- Respond only by calling the " + TOOL_NAME + " tool."
    )


def _tool(config: Config) -> dict:
    return {
        "name": TOOL_NAME,
        "description": "Report the feelings in the message and how strong each is.",
        "input_schema": {
            "type": "object",
            "properties": {
                "feelings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "enum": list(config.feelings)},
                            "percent": {"type": "integer", "minimum": 0, "maximum": 100},
                            "word": {"type": "string"},
                        },
                        "required": ["id", "percent"],
                    },
                },
                "unmapped": {"type": ["string", "null"]},
            },
            "required": ["feelings"],
        },
    }


def _valid(raw, config: Config) -> bool:
    """Right shape, and something usable: a known feeling, or a reason why there is none."""
    if not isinstance(raw, dict) or not isinstance(raw.get("feelings"), list):
        return False
    unmapped = raw.get("unmapped")
    if unmapped is not None and not isinstance(unmapped, str):
        return False
    return bool(feelings.clean(raw["feelings"], config)) or bool((unmapped or "").strip())


def normalize(raw: dict, config: Config) -> StimulusPlan:
    """Known feelings, and the senses they send by the fixed table (flybrain.feelings)."""
    felt = feelings.clean(raw.get("feelings"), config)
    if felt:
        return StimulusPlan(channels=feelings.to_channels(felt, config), unmapped=None, feelings=felt,
                            feeling_words=feelings.clean_words(raw.get("feelings"), felt))
    return StimulusPlan(channels=[], unmapped=(raw.get("unmapped") or "").strip() or NO_CHANNEL)


DEFAULT_MODEL = "claude-opus-5-5"


def model_name(env=None) -> str:
    env = os.environ if env is None else env
    return env.get("FLYBRAIN_MODEL") or DEFAULT_MODEL


def _call(client, text: str, config: Config, model: str | None = None):
    resp = client.messages.create(
        model=model or model_name(),
        max_tokens=500,
        system=_system_prompt(config),
        tools=[_tool(config)],
        # Forced tool_choice ({"type":"tool"}) returns 400 on claude-opus-5-5; "auto" plus
        # the system-prompt instruction is the supported form. Bad output is retried.
        tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": text}],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use":
            return block.input
    return None


def _reason(e: Exception) -> str:
    """A short, user-facing reason; the full error goes to the log only."""
    log.warning("Claude translator error: %s", e)
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude HTTP {e.status_code}"
    if isinstance(e, anthropic.APITimeoutError):
        return "Claude timed out"
    if isinstance(e, anthropic.APIConnectionError):
        return "Claude not reachable"
    return "Claude error"


def translate(text: str, config: Config, client=None, env=None) -> StimulusPlan:
    """`env` (default os.environ) supplies ANTHROPIC_API_KEY and FLYBRAIN_MODEL, so the settings
    file can provide them without touching the process environment."""
    if client is None:
        if not (env if env is not None else os.environ).get("ANTHROPIC_API_KEY"):
            raise TranslatorUnavailable("ANTHROPIC_API_KEY is not set")
        kw = {} if env is None else {"api_key": env["ANTHROPIC_API_KEY"]}
        client = anthropic.Anthropic(timeout=20.0, max_retries=1, **kw)
    for _ in range(2):
        try:
            raw = _call(client, text, config, model_name(env))
        except anthropic.AnthropicError as e:
            raise TranslatorUnavailable(_reason(e)) from e
        if _valid(raw, config):
            return dataclasses.replace(normalize(raw, config), source=SOURCE)
    return StimulusPlan(channels=[], unmapped=NO_CHANNEL, source=SOURCE)
