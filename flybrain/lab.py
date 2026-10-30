"""The fly lab: word-learning experiments run as background jobs (spec §9).

Jobs run one at a time (lab lock) and every simulation goes through
FlyService.run_exclusive, so the Lab and chat share one simulation lock.
"""
import hashlib
import logging
import re
import threading
import unicodedata
import uuid

import numpy as np

from flybrain import brain
from flybrain.odor import normalize_word, odor_code
from flybrain.protocol import ProtocolRequest, run_protocol, test_preference
from flybrain.vault import _valence

log = logging.getLogger(__name__)

MAX_MEMORIES = 3
# Scripts written without spaces between words: a learned word in one of these is
# matched as a substring; any other word is matched as a whole word.
_NO_SPACE_SCRIPTS = ("THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN", "CJK", "HIRAGANA", "KATAKANA",
                     "HALFWIDTH KATAKANA", "BOPOMOFO", "YI ")


def _spaced_char(c: str) -> bool:
    """True for a letter/digit of a script that separates words with spaces."""
    if not (c.isalnum() or unicodedata.category(c).startswith("M")):
        return False
    name = unicodedata.name(c, "")
    return not name.startswith(_NO_SPACE_SCRIPTS)


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).lower())


def _find(word: str, text: str) -> int:
    """Position of `word` in normalised `text`, or -1."""
    if not any(_spaced_char(c) for c in word):
        return text.find(word)
    m = re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text)
    return m.start() if m else -1


def _checksum(memories: dict) -> str:
    h = hashlib.sha256()
    for word in sorted(memories):
        mem = memories[word]
        h.update(word.encode("utf-8") + b"\0")
        h.update(np.asarray(mem.factors, dtype=np.float64).tobytes())
        h.update(repr(float(mem.scale)).encode())
    return h.hexdigest()


class LabService:
    def __init__(self, weights, mcfg, vault, fly_service, channels_cfg, settings,
                 simulate_fn=brain.simulate, model_params: dict | None = None):
        self.base = weights
        self.mcfg = mcfg
        self.vault = vault
        self.fly = fly_service
        self.channels_cfg = channels_cfg
        self.settings = settings
        self.model_params = model_params
        self._simulate_fn = simulate_fn
        self._lab_lock = threading.Lock()  # one job at a time
        self._vault_lock = threading.RLock()  # vault reads/writes from jobs and requests
        self._jobs: dict[str, dict] = {}
        self._mem_cache: dict[str, dict] = {}  # word -> memory line, valid for _mem_sig
        self._mem_sig: str | None = None

    def _simulate(self, weights, inputs, settings):
        return self.fly.run_exclusive(lambda: self._simulate_fn(weights, inputs, settings))

    def _invalidate(self) -> None:
        with self._vault_lock:
            self._mem_cache = {}
            self._mem_sig = None

    # ----- jobs ----------------------------------------------------------------------------
    def start(self, req: ProtocolRequest, fly: str) -> str:
        """Validate (ValueError / SameWordError) and queue a job; returns its id."""
        if fly not in ("fresh", "memory"):
            raise ValueError(f"unknown fly: {fly!r}")
        req.validate()
        job_id = uuid.uuid4().hex
        job = {"state": "queued", "trials": [], "result": None, "error": None, "vault_note": None}
        self._jobs[job_id] = job
        threading.Thread(target=self._run, args=(job, req, fly), daemon=True,
                         name=f"lab-{job_id[:8]}").start()
        return job_id

    def _run(self, job: dict, req: ProtocolRequest, fly: str) -> None:
        with self._lab_lock:
            job["state"] = "running"
            try:
                if fly == "memory":
                    with self._vault_lock:
                        memories = self.vault.sync()
                else:
                    memories = {}
                out = run_protocol(req, self.base, self.mcfg, memories, self._simulate, self.settings,
                                   self.channels_cfg, on_trial=job["trials"].append)
                if fly == "memory":
                    cs = req.cs_plus
                    with self._vault_lock:
                        note = self.vault.apply_experiment(
                            out["updated"], req, out["trials"], out["result"],
                            {cs: odor_code(cs, self.mcfg.glomeruli)}, model_params=self.model_params)
                        self._invalidate()
                    job["vault_note"] = str(note)
                job["result"] = out["result"]
                job["state"] = "done"
            except Exception as e:  # noqa: BLE001 - shown to the user; memory unchanged
                log.exception("lab job failed")
                job["error"] = f"{type(e).__name__}: {e}"
                job["state"] = "failed"

    def job(self, job_id: str) -> dict:
        """{state, trials, result?, error?, vault_note?}; KeyError if unknown."""
        job = self._jobs[job_id]
        return {**job, "trials": list(job["trials"])}

    # ----- memory --------------------------------------------------------------------------
    def memory(self) -> dict:
        with self._vault_lock:
            words = self.vault.summary()
            return {"words": words, "warnings": list(self.vault.warnings)}

    def reset(self) -> str:
        with self._lab_lock, self._vault_lock:  # never between a memory job's sync and write
            path = self.vault.reset()
            self._invalidate()
        return str(path)

    def odor(self, word: str) -> dict:
        w = normalize_word(word)
        return {"word": w, "glomeruli": odor_code(w, self.mcfg.glomeruli)}

    def memories_for(self, text: str) -> list[dict]:
        """Up to 3 learned words found in `text`, each with a cached single-word test vs air."""
        with self._vault_lock:
            memories = self.vault.sync()
            sig = _checksum(memories)
            if sig != self._mem_sig:
                self._mem_cache, self._mem_sig = {}, sig
            cache = self._mem_cache
        norm = _norm_text(text)
        found = sorted((pos, w) for w, mem in memories.items()
                       if mem.scale > 0 and (pos := _find(w, norm)) >= 0)
        out = []
        for _, word in found[:MAX_MEMORIES]:
            if word not in cache:
                res = test_preference(word, None, self.base, self.mcfg, memories, self._simulate,
                                      self.settings)
                pi = float(res["pi"])
                cache[word] = {"word": word, "valence": _valence(pi), "pi_vs_air": pi}
            out.append(dict(cache[word]))
        return out
