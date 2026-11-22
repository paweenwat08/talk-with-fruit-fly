"""The fly lab: word-learning experiments run as background jobs (spec §9).

Jobs run one at a time (lab lock) and every simulation goes through
FlyService.run_exclusive, so the Lab and chat share one simulation lock.
"""
import hashlib
import tempfile
from pathlib import Path
import logging
import threading
import uuid

import numpy as np

from flybrain import answer_store, answers as qa, brain, memory_zip
from flybrain.odor import normalize_word, odor_code
from flybrain.protocol import ProtocolRequest, run_protocol, test_preference
from flybrain.vault import _valence
from flybrain.words import find, norm_text

log = logging.getLogger(__name__)

MAX_MEMORIES = 3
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
                 simulate_fn=brain.simulate, model_params: dict | None = None, starter_dir=None):
        self.base = weights
        self.mcfg = mcfg
        self.vault = vault
        self.fly = fly_service
        self.channels_cfg = channels_cfg
        self.settings = settings
        self.model_params = model_params
        self.starter_dir = starter_dir  # the starter fly (repo starter/); None: not available
        self._simulate_fn = simulate_fn
        self._lab_lock = threading.Lock()  # one job at a time
        self._vault_lock = threading.RLock()  # vault reads/writes from jobs and requests
        self._jobs: dict[str, dict] = {}
        self._mem_cache: dict[str, dict] = {}  # word -> memory line, valid for _mem_sig
        self._mem_sig: str | None = None
        self._answer_cache: dict[tuple, dict] = {}  # (answers.npz signature, cue) -> answer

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
            return {"words": words, "warnings": list(self.vault.warnings),
                    "starter_available": self._starter_ok()}

    def _starter_ok(self) -> bool:
        from pathlib import Path
        return self.starter_dir is not None and (Path(self.starter_dir) / "Words").is_dir()

    def start_from_starter(self) -> str:
        """Archive this fly's memory (like reset), then load the starter fly. FileNotFoundError if missing."""
        if not self._starter_ok():
            raise FileNotFoundError(str(self.starter_dir))
        with self._lab_lock, self._vault_lock:
            path = self.vault.reset()
            self.vault.seed_from(self.starter_dir)
            self._invalidate()
            self._answer_cache = {}
        return str(path)

    def export_zip(self) -> bytes:
        """This fly's memory as one .zip (flybrain.memory_zip)."""
        with self._vault_lock:
            self.vault.sync()
            return memory_zip.pack(self.vault.root)

    def import_zip(self, data: bytes) -> str:
        """Archive this fly's memory (like reset), then load the one in `data`.
        ValueError, with nothing changed, if `data` isn't a fly's memory."""
        files = memory_zip.read(data)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            for name, body in files.items():
                (src / name).parent.mkdir(parents=True, exist_ok=True)
                (src / name).write_bytes(body)
            (src / "Words").mkdir(exist_ok=True)  # a fly with only trained answers has no words
            with self._lab_lock, self._vault_lock:
                path = self.vault.reset()
                self.vault.seed_from(src)
                self._invalidate()
                self._answer_cache = {}
        return str(path)

    def reset(self) -> str:
        with self._lab_lock, self._vault_lock:  # never between a memory job's sync and write
            path = self.vault.reset()
            self._invalidate()
            self._answer_cache = {}
        return str(path)

    # ----- trained answers (design 2026-11-21-train-to-answer) -------------------------------
    def start_answers(self, raw_items) -> str:
        """Validate (ValueError) and queue a training job; saved to the vault only if it finishes."""
        items = qa.parse_items(raw_items)
        job_id = uuid.uuid4().hex
        job = {"state": "queued", "trials": [], "result": None, "error": None, "vault_note": None,
               "total": qa.total_trials(items)}
        self._jobs[job_id] = job
        threading.Thread(target=self._run_answers, args=(job, items), daemon=True,
                         name=f"answers-{job_id[:8]}").start()
        return job_id

    def _run_answers(self, job: dict, items) -> None:
        with self._lab_lock:
            job["state"] = "running"
            try:
                factors = qa.train_answers(items, self.base, self.mcfg, self._simulate, self.settings,
                                           on_trial=job["trials"].append)
                result = qa.self_test(items, self.base, self.mcfg, factors, self._simulate, self.settings)
                with self._vault_lock:
                    note = answer_store.save(self.vault.root, items, factors, result, self.mcfg.syn_key)
                    self._answer_cache = {}
                job["vault_note"] = str(note)
                job["result"] = result
                job["state"] = "done"
            except Exception as e:  # noqa: BLE001 - shown to the user; saved answers unchanged
                log.exception("answer training failed")
                job["error"] = f"{type(e).__name__}: {e}"
                job["state"] = "failed"

    def _load_answers(self):
        """(store dict | None, npz signature); AnswerStoreError propagates."""
        with self._vault_lock:
            path = self.vault.root / answer_store.FOLDER / answer_store.NPZ
            try:
                st = path.stat()
            except OSError:
                return None, None
            return answer_store.load(self.vault.root, self.mcfg.syn_key), (st.st_mtime_ns, st.st_size)

    def answers(self) -> dict:
        try:
            store, _ = self._load_answers()
        except answer_store.AnswerStoreError as e:
            return {"items": [], "score": None, "trained": None, "warning": str(e)}
        if store is None:
            return {"items": [], "score": None, "trained": None}
        return {"items": store["result"]["items"], "score": store["result"]["score"], "trained": store["trained"]}

    def answer_for(self, text: str) -> dict | None:
        """The brain's answer for the first trained cue in `text`, or None."""
        try:
            store, sig = self._load_answers()
        except answer_store.AnswerStoreError:
            return None
        if store is None:
            return None
        norm = norm_text(text)
        found = [(pos, k) for k, it in enumerate(store["items"]) if (pos := find(it.cue, norm)) >= 0]
        if not found:
            return None
        item = store["items"][min(found)[1]]  # earliest in the text; same spot: first trained
        key = (sig, item.cue)
        with self._vault_lock:
            cached = self._answer_cache.get(key)
        if cached is None:
            cached = qa.answer(item.cue, item.options, self.base, self.mcfg, store["factors"],
                               self._simulate, self.settings)
            with self._vault_lock:
                self._answer_cache[key] = cached
        return dict(cached)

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
        norm = norm_text(text)
        found = sorted((pos, w) for w, mem in memories.items()
                       if mem.scale > 0 and (pos := find(w, norm)) >= 0)
        out = []
        for _, word in found[:MAX_MEMORIES]:
            if word not in cache:
                res = test_preference(word, None, self.base, self.mcfg, memories, self._simulate,
                                      self.settings)
                pi = float(res["pi"])
                cache[word] = {"word": word, "valence": _valence(pi), "pi_vs_air": pi}
            out.append(dict(cache[word]))
        return out
