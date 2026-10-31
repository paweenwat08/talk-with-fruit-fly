"""Locally saved settings (.env.flybrain.json, git-ignored) for the message translator.

File values override environment variables; environment variables fill in what the file doesn't
set. API keys are stored in the file but never returned to the page, never logged and never
written into os.environ: the translator gets them through a merged copy of the environment."""
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Callable

from flybrain.translators import ollama

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = PROJECT_ROOT / ".env.flybrain.json"

# settings key -> the environment variable the translators read
ENV_NAMES = {
    "translator": "FLYBRAIN_TRANSLATOR",
    "ollama_host": "OLLAMA_HOST",
    "ollama_model": "OLLAMA_MODEL",
    "local_base_url": "FLYBRAIN_LOCAL_BASE_URL",
    "local_model": "FLYBRAIN_LOCAL_MODEL",
    "openai_base_url": "FLYBRAIN_OPENAI_BASE_URL",
    "openai_model": "FLYBRAIN_OPENAI_MODEL",
    "openai_api_key": "FLYBRAIN_OPENAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
}
SECRETS = ("openai_api_key", "anthropic_api_key")
DEFAULTS = {"translator": "auto", "ollama_host": ollama.DEFAULT_HOST, "ollama_model": ollama.DEFAULT_MODEL,
            "local_base_url": "", "local_model": "", "openai_base_url": "", "openai_model": ""}
TRANSLATORS = ("auto", "ollama", "local", "openai", "claude", "keyword")

log = logging.getLogger(__name__)


def settings_path(env=None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("FLYBRAIN_SETTINGS") or DEFAULT_FILE).resolve()


def load_settings(path) -> dict:
    """Known string settings from the file; a missing or unreadable file is {}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("settings file %s is unreadable; ignoring it", path)
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in ENV_NAMES and isinstance(v, str) and v}


def save_settings(path, updates: dict) -> dict:
    """Apply `updates` (None or "" deletes a key) and write the file atomically."""
    unknown = set(updates) - set(ENV_NAMES)
    if unknown:
        raise KeyError(f"unknown settings: {sorted(unknown)}")
    path = Path(path)
    data = load_settings(path)
    for k, v in updates.items():
        if v is None or v == "":
            data.pop(k, None)
        else:
            data[k] = str(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return data


def merged_env(settings: dict, env=None) -> dict:
    """A copy of `env` (default os.environ) with the file settings on top."""
    merged = dict(os.environ if env is None else env)
    for k, v in settings.items():
        if k in ENV_NAMES and v:
            merged[ENV_NAMES[k]] = v
    return merged


def _effective(key: str, settings: dict, env) -> tuple[str | None, str | None]:
    if settings.get(key):
        return settings[key], "file"
    if env.get(ENV_NAMES[key]):
        return env[ENV_NAMES[key]], "env"
    if key in DEFAULTS:
        return DEFAULTS[key], "default"
    return None, None


def public_view(settings: dict, env=None) -> dict:
    """Effective non-secret values and where each came from; for keys only whether one is set."""
    env = os.environ if env is None else env
    view, sources = {}, {}
    for key in ENV_NAMES:
        value, source = _effective(key, settings, env)
        sources[key] = source
        if key in SECRETS:
            view[f"{key}_set"] = bool(value)
        else:
            view[key] = value
    view["sources"] = sources
    return view


class ActiveTranslator:
    """The current message translator; `rebuild()` swaps it (thread-safe) after settings change.

    FlyService calls this like any translate function. Built on first use, so creating it costs
    nothing (auto mode probes Ollama for up to 2 s)."""

    def __init__(self, build: Callable[[], Callable], env_fn: Callable[[], dict] | None = None,
                 transport=None, path: Path | None = None, base_env=None):
        self._build = build
        self._env_fn = env_fn or (lambda: dict(os.environ))
        self.transport = transport
        self.path = path  # the settings file (None: not backed by one)
        self.base_env = os.environ if base_env is None else base_env  # without the file
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()  # one settings change (write + rebuild) at a time
        self._current = None

    def current(self):
        with self._lock:
            if self._current is None:
                self._current = self._build()
            return self._current

    def rebuild(self):
        new = self._build()  # outside the lock: calls in flight keep the old translator
        with self._lock:
            self._current = new
        return new

    def apply(self, change: Callable[[], object]):
        """Run `change` (e.g. a settings write) then rebuild, with no other apply in between, so
        overlapping saves can't lose an update or leave a translator built from older settings."""
        with self._save_lock:
            change()
            return self.rebuild()

    def env(self) -> dict:
        """The merged environment the translator is built from (contains keys: never return it)."""
        return self._env_fn()

    @property
    def label(self) -> str:
        return getattr(self.current(), "label", "unknown")

    def __call__(self, text, config):
        return self.current()(text, config)


def active_from_settings(path=None, env=None, transport=None) -> ActiveTranslator:
    """An ActiveTranslator built from the settings file at `path` over `env` (default os.environ)."""
    from flybrain.translators import make_translator
    path = settings_path() if path is None else Path(path)

    def env_now() -> dict:
        return merged_env(load_settings(path), os.environ if env is None else env)
    return ActiveTranslator(lambda: make_translator(env_now(), transport=transport), env_now, transport,
                            path=path, base_env=env)
