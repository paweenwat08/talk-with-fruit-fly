"""Claude stimulus translator: free text -> StimulusPlan. Never sees simulation results."""
import dataclasses
import logging
import os

import anthropic

from .models import Config, StimulusPlan

INTENSITIES = {"low": 0, "med": 1, "high": 2}
NO_CHANNEL = "no sensory channel for this"
TOOL_NAME = "report_stimuli"
SOURCE = "Claude"
log = logging.getLogger(__name__)


class TranslatorUnavailable(Exception):
    """No API key, or the Claude API / connection failed."""


def _system_prompt(config: Config) -> str:
    lines = [f"- {c.id} ({c.label}): {c.meaning}" for c in config.channels.values()]
    return (
        "You translate a person's message to a fruit fly into the sensory stimuli the fly "
        "would physically experience. The message may be in any language.\n\n"
        "Available sensory channels:\n" + "\n".join(lines) + "\n\n"
        "Rules:\n"
        "- Map only to the channels listed above; never invent a channel.\n"
        "- For each channel you use, pick an intensity: low, med or high.\n"
        "- If nothing a fly could physically sense is described (feelings, questions, "
        "abstract talk), return no channels and set `unmapped` to a short reason that "
        "names the closest channels the person could try.\n"
        "- Respond only by calling the " + TOOL_NAME + " tool."
    )


def _tool(config: Config) -> dict:
    return {
        "name": TOOL_NAME,
        "description": "Report the sensory stimuli to deliver to the fly.",
        "input_schema": {
            "type": "object",
            "properties": {
                "channels": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "enum": list(config.channels)},
                            "intensity": {"type": "string", "enum": list(INTENSITIES)},
                        },
                        "required": ["id", "intensity"],
                    },
                },
                "unmapped": {"type": ["string", "null"]},
            },
            "required": ["channels"],
        },
    }


def _valid(raw) -> bool:
    if not isinstance(raw, dict) or not isinstance(raw.get("channels"), list):
        return False
    return all(
        isinstance(i, dict) and isinstance(i.get("id"), str) and i.get("intensity") in INTENSITIES
        for i in raw["channels"]
    ) and (raw.get("unmapped") is None or isinstance(raw["unmapped"], str))


def normalize(raw: dict, config: Config) -> StimulusPlan:
    best: dict[str, str] = {}
    for item in raw.get("channels", []):
        cid, inten = item["id"], item["intensity"]
        if cid not in config.channels:
            continue
        if cid not in best or INTENSITIES[inten] > INTENSITIES[best[cid]]:
            best[cid] = inten
    if best:
        return StimulusPlan(channels=list(best.items()), unmapped=None)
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
        if _valid(raw):
            return dataclasses.replace(normalize(raw, config), source=SOURCE)
    return StimulusPlan(channels=[], unmapped=NO_CHANNEL, source=SOURCE)
