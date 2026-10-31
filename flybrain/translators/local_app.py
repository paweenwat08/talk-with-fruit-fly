"""A model running in another app on this computer (LM Studio, Jan, llama.cpp server...), through its
OpenAI-compatible local server. No API key; only loopback URLs are accepted.

The base URL and model are optional: unset, the presets below are probed and the first loaded model
is used. Asks for the channel schema as `json_schema`; an app that rejects it (HTTP 400) is asked
once more without, relying on the prompt."""
import ipaddress
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.parse import urlparse

import httpx

from flybrain.models import Config, StimulusPlan
from flybrain.translator import TranslatorUnavailable

from . import _llm

# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and costs ~2 s per connection.
PRESETS = (
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("Jan", "http://127.0.0.1:1337/v1"),
    ("llama.cpp", "http://127.0.0.1:8080/v1"),
)
# auto mode probes only these: 8080 is too common a port to assume it is llama.cpp
AUTO_PROBE = ("http://127.0.0.1:1234/v1", "http://127.0.0.1:1337/v1")
TIMEOUT_S = 60.0
HOW = ('Respond only with a JSON object with keys "feelings" (a list of {"id": <feeling id>, '
       '"percent": <integer 0-100>}) and "unmapped" (a short string, or null).')
NOT_FOUND = "no local AI app found (start its local server and load a model)"


def is_local(url: str) -> bool:
    try:
        u = urlparse(url)
    except ValueError:
        return False
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    if u.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(u.hostname).is_loopback
    except ValueError:
        return False


def _models(base: str, transport, timeout: float) -> tuple[bool, list[str]]:
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            resp = client.get(f"{base.rstrip('/')}/models")
            resp.raise_for_status()
            names = {m.get("id") for m in resp.json().get("data", [])}
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return False, []
    return True, sorted(n for n in names if isinstance(n, str) and n)


def _probe(bases, transport, timeout: float) -> dict[str, tuple[bool, list[str]]]:
    """GET {base}/models for each base in parallel, within `timeout` seconds overall."""
    pool = ThreadPoolExecutor(max(1, len(bases)))
    try:
        futures = {base: pool.submit(_models, base, transport, timeout) for base in bases}
        wait(futures.values(), timeout=timeout)
        return {b: f.result() if f.done() else (False, []) for b, f in futures.items()}
    finally:
        pool.shutdown(wait=False)


def list_models(base: str, transport=None, timeout: float = 2.0) -> tuple[bool, list[str]]:
    """(reachable, sorted model ids) from the app at `base`; a non-local URL is never contacted."""
    if not is_local(base):
        return False, []
    return _probe([base], transport, timeout)[base]


def find(env=None, transport=None, timeout: float = 2.0) -> tuple[str, list[str]] | None:
    """(base URL, its loaded models) of the first running local app with a model loaded, or None.

    A saved base URL is the only one tried; otherwise the auto-probe presets, in order."""
    env = os.environ if env is None else env
    saved = (env.get("FLYBRAIN_LOCAL_BASE_URL") or "").strip()
    if saved and not is_local(saved):
        return None
    bases = [saved] if saved else list(AUTO_PROBE)
    found = _probe(bases, transport, timeout)
    for base in bases:
        reachable, models = found[base]
        if reachable and models:
            return base, models
    return None


def discover(env=None, transport=None, timeout: float = 2.0) -> tuple[str, str] | None:
    """(base URL, model) of a running local app: the saved model if the app lists it, else its first."""
    env = os.environ if env is None else env
    hit = find(env, transport, timeout)
    if hit is None:
        return None
    base, models = hit
    wanted = (env.get("FLYBRAIN_LOCAL_MODEL") or "").strip()
    return base, wanted if wanted in models else models[0]


def label(found: tuple[str, str] | None) -> str:
    return f"{found[1]} (local app)" if found else "local AI app (not found)"


def translate(text: str, config: Config, env=None, transport=None,
              found: tuple[str, str] | None = None) -> StimulusPlan:
    env = os.environ if env is None else env
    saved = (env.get("FLYBRAIN_LOCAL_BASE_URL") or "").strip()
    if saved and not is_local(saved):
        raise TranslatorUnavailable("the local app URL must be on this computer")
    found = found or discover(env, transport)
    if found is None:
        raise TranslatorUnavailable(NOT_FOUND)
    base, m = found
    body = {
        "model": m,
        "messages": [{"role": "system", "content": _llm.json_prompt(config, HOW)},
                     {"role": "user", "content": text}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "stimulus", "schema": _llm.schema(config)}},
        "temperature": 0,
    }
    url = f"{base.rstrip('/')}/chat/completions"
    with httpx.Client(transport=transport, timeout=TIMEOUT_S) as client:
        def fetch():
            try:
                data = _llm.post(client, url, body, "local app")
            except TranslatorUnavailable as e:
                if "response_format" not in body or not str(e).endswith("HTTP 400"):
                    raise
                body.pop("response_format")  # this app can't do structured output
                data = _llm.post(client, url, body, "local app")
            return _llm.extract_json(_llm.dig(data, "choices", 0, "message", "content"))
        return _llm.run(fetch, config, label(found))


class Backend:
    """The local-app translator for one settings state. Remembers the app it found; when that stops
    answering (app closed, model switched) it looks once more and retries. While no app is found it
    looks again at most every RETRY_S seconds, so messages don't each wait for the probe."""
    RETRY_S = 30.0

    def __init__(self, env, transport=None, found=None, clock=time.monotonic):
        self.env, self.transport, self.found = env, transport, found
        self._clock = clock
        self._missed_at = None
        self._lock = threading.Lock()
        self.on_change = None  # called with the new `found` when it changes

    def _find(self):
        found = discover(self.env, self.transport)
        with self._lock:
            changed = found != self.found
            self.found = found
            self._missed_at = None if found else self._clock()
        if changed and self.on_change:
            self.on_change(found)
        return found

    def __call__(self, text: str, config: Config) -> StimulusPlan:
        with self._lock:
            found, missed = self.found, self._missed_at
        if found is None:
            if missed is not None and self._clock() - missed < self.RETRY_S:
                raise TranslatorUnavailable(NOT_FOUND)
            found = self._find()
            if found is None:
                raise TranslatorUnavailable(NOT_FOUND)
        try:
            return translate(text, config, self.env, self.transport, found=found)
        except TranslatorUnavailable:
            fresh = self._find()
            if fresh is None or fresh == found:
                raise
            return translate(text, config, self.env, self.transport, found=fresh)
