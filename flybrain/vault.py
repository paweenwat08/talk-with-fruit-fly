"""The Obsidian vault: the fly's readable, editable memory (spec section 8).

Layout: Fly.md, Words/<slug>.md, Experiments/*.md, Memory/<slug>.npz, Archive/<timestamp>/.
The vault is the source of truth: sync() re-reads it. Notes hold the user-editable
`memory_scale`; the .npz holds the per-synapse factors plus a copy of the app-written
fields, so a user's edit to those fields can be detected and restored on the next write.
"""
import json
import math
import os
import re
import shutil
import tempfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import yaml

from flybrain.memory import WordMemory
from flybrain.odor import normalize_word

MODEL_LABEL = ("Connectome-wired rate model of the fly's memory centre — wiring from FlyWire v783; "
               "starting KC→MBON strengths assumed equal; firing-rate dynamics, not spikes.")

_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
             *(f"lpt{i}" for i in range(1, 10))}
_ILLEGAL = set('<>:"/\\|?*%#^[]')  # Windows-illegal, '%' (the escape itself), wikilink-breaking
APP_FIELDS = ("word", "glomeruli", "valence", "pi_vs_air", "pairings",
              "first_learned", "last_updated", "memory_file")


def _enc(c: str) -> str:
    return "".join(f"%{b:02X}" for b in c.encode("utf-8"))


def _plain(x):
    """Numpy/tuple -> plain Python so yaml and json can serialise it."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _norm(x):
    """Comparable form of a frontmatter value (Obsidian may rewrite dates as date objects)."""
    if isinstance(x, (datetime, date)):
        return x.isoformat(timespec="seconds") if isinstance(x, datetime) else x.isoformat()
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    return x


def _valence(pi_vs_air: float) -> str:
    return "approach" if pi_vs_air > 0.1 else "avoid" if pi_vs_air < -0.1 else "neutral"


def _atomic(path: Path, write) -> None:
    """write(fileobj) to a temp file beside `path`, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_text(path: Path, text: str) -> None:
    _atomic(path, lambda f: f.write(text.encode("utf-8")))


def _sig(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _split_note(text: str) -> tuple[dict, str]:
    """(frontmatter dict, body); ValueError if there is no valid YAML frontmatter mapping."""
    m = re.match(r"\A---[ \t]*\n(.*?\n)?---[ \t]*(?:\n|\Z)", text, re.S)
    if not m:
        raise ValueError("no frontmatter between --- lines")
    try:
        fm = yaml.safe_load(m.group(1) or "")
    except yaml.YAMLError as e:
        raise ValueError(f"invalid YAML: {str(e).splitlines()[0]}") from e
    if not isinstance(fm, dict):
        raise ValueError("frontmatter is not a mapping")
    return fm, text[m.end():]


def _note_text(fm: dict, body: str) -> str:
    head = yaml.safe_dump(_plain(fm), sort_keys=False, allow_unicode=True, default_flow_style=False)
    return f"---\n{head}---\n{body}"


class Vault:
    def __init__(self, root: Path, mcfg):
        self.root = Path(root)
        self.mcfg = mcfg
        self.warnings: list[str] = []
        self._key_index = {(int(a), int(b)): i for i, (a, b) in enumerate(np.asarray(mcfg.syn_key))}
        self._cache: dict[str, dict] = {}  # stem -> {sig, entry}, keyed by file signatures
        self._pending: set[str] = set()  # stems whose app fields must be restored on next write
        self._words: dict[str, dict] = {}  # stem -> parsed entry from the last sync

    # ----- paths ---------------------------------------------------------------------------
    @staticmethod
    def slug(word: str) -> str:
        s = "".join(_enc(c) if (c in _ILLEGAL or ord(c) < 32) else c for c in word)
        if s and s[-1] in ". ":  # Windows strips a trailing dot or space
            s = s[:-1] + _enc(s[-1])
        if s.split(".")[0].lower() in _RESERVED:
            s += "%RES"  # never produced by encoding, so it cannot collide with another word
        return s or "%EMPTY"

    @property
    def _words_dir(self):
        return self.root / "Words"

    @property
    def _mem_dir(self):
        return self.root / "Memory"

    @property
    def _exp_dir(self):
        return self.root / "Experiments"

    def _archive_dir(self) -> Path:
        base = self.root / "Archive"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        d, k = base / stamp, 1
        while d.exists():
            k += 1
            d = base / f"{stamp}-{k}"
        d.mkdir(parents=True)
        return d

    # ----- reading -------------------------------------------------------------------------
    def _load_npz(self, path: Path):
        """(meta dict | None, factors ndarray); ValueError if bad or mismatched."""
        try:
            with np.load(path, allow_pickle=False) as z:
                pre, post, fac = z["pre_root"], z["post_root"], z["factor"]
                meta = json.loads(str(z["meta"])) if "meta" in z.files else None
        except Exception as e:  # noqa: BLE001 - any unreadable file is just skipped
            raise ValueError(f"unreadable memory file ({type(e).__name__})") from e
        if not (pre.shape == post.shape == fac.shape and pre.ndim == 1):
            raise ValueError("memory file arrays have inconsistent shapes")
        if not np.all(np.isfinite(fac)) or np.any(fac <= 0):
            raise ValueError("memory file has invalid factors")
        factors = np.ones(len(self._key_index), dtype=np.float64)
        for a, b, f in zip(pre.tolist(), post.tolist(), fac.tolist()):
            i = self._key_index.get((int(a), int(b)))
            if i is None:
                raise ValueError("memory file does not match the current KC->MBON synapse set")
            factors[i] = f
        return meta, factors

    def _parse(self, stem: str, zstem: str) -> dict:
        """Parse one word (note + npz) into an entry; entry['error'] is set when it must be skipped."""
        note, npz = self._words_dir / f"{stem}.md", self._mem_dir / f"{zstem}.npz"
        warns: list[str] = []
        try:
            with open(note, encoding="utf-8-sig") as f:
                fm, body = _split_note(f.read())
        except (OSError, UnicodeDecodeError, ValueError) as e:
            return {"error": f"Words/{stem}.md skipped: malformed note ({e})", "warns": warns}
        try:
            meta, factors = self._load_npz(npz)
        except ValueError as e:
            return {"error": f"Memory/{stem}.npz skipped: {e}", "warns": warns}
        if meta is None:
            meta = {k: fm.get(k) for k in APP_FIELDS}  # npz without meta: trust the note
        word = meta.get("word")
        if not isinstance(word, str) or not word:
            return {"error": f"Words/{stem}.md skipped: malformed note (no word)", "warns": warns}
        restore = False
        for k in APP_FIELDS:
            if _norm(fm.get(k)) != _norm(meta.get(k)):
                restore = True
                warns.append(f"Words/{stem}.md: app-written field '{k}' was edited; "
                             "it will be restored on the next write")
        scale, raw = 1.0, fm.get("memory_scale")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            warns.append(f"Words/{stem}.md: memory_scale {raw!r} is not a number; using 1.0")
            restore = restore or raw is None  # a missing value is filled in on the next write
        else:
            scale = min(1.0, max(0.0, float(raw)))
            if scale != raw:
                warns.append(f"Words/{stem}.md: memory_scale {raw} clamped to {scale}")
        return {"meta": meta, "scale": scale, "factors": factors, "body": body, "warns": warns,
                "restore": restore, "error": None}

    def sync(self) -> dict[str, WordMemory]:
        self.warnings = []
        notes = {p.stem.casefold(): p.stem for p in self._words_dir.glob("*.md")} if self._words_dir.is_dir() else {}
        npzs = {p.stem.casefold(): p.stem for p in self._mem_dir.glob("*.npz")} if self._mem_dir.is_dir() else {}
        for key in sorted(set(npzs) - set(notes)):  # note deleted: forget the word, keep the file
            stem = npzs[key]
            try:
                os.replace(self._mem_dir / f"{stem}.npz", self._archive_dir() / f"{stem}.npz")
            except OSError as e:
                self.warnings.append(f"Memory/{stem}.npz could not be archived: {e}")
            self._cache.pop(key, None)
        self._words, memories = {}, {}
        for key in sorted(set(notes) & set(npzs)):
            stem, zstem = notes[key], npzs[key]
            sig = (_sig(self._words_dir / f"{stem}.md"), _sig(self._mem_dir / f"{zstem}.npz"))
            hit = self._cache.get(key)
            if hit is None or hit["sig"] != sig:
                hit = {"sig": sig, "entry": self._parse(stem, zstem)}
                self._cache[key] = hit
            e = hit["entry"]
            self.warnings += e["warns"]
            if e["error"]:
                self.warnings.append(e["error"])
                continue
            (self._pending.add if e["restore"] else self._pending.discard)(key)
            self._words[key] = e
            word = e["meta"]["word"]
            memories[word] = WordMemory(word, e["factors"].copy(), e["scale"])
        for key in sorted(set(notes) - set(npzs)):
            self.warnings.append(f"Words/{notes[key]}.md skipped: no memory file Memory/{notes[key]}.npz")
        for key in set(self._cache) - set(notes) - set(npzs):
            del self._cache[key]
        return memories

    # ----- writing -------------------------------------------------------------------------
    def _write_word(self, stem: str, meta: dict, scale: float, factors: np.ndarray, body: str) -> None:
        idx = np.flatnonzero(factors != 1.0)
        key = np.asarray(self.mcfg.syn_key)
        meta_json = json.dumps(_plain(meta), ensure_ascii=False)

        def w(f):
            np.savez(f, pre_root=key[idx, 0], post_root=key[idx, 1],
                     factor=np.asarray(factors, dtype=np.float64)[idx], meta=np.array(meta_json))

        fm = {**{k: meta[k] for k in APP_FIELDS}, "memory_scale": float(scale)}
        _atomic_text(self._words_dir / f"{stem}.md", _note_text(fm, body))
        _atomic(self._mem_dir / f"{stem}.npz", w)

    @staticmethod
    def _default_body(word: str) -> str:
        return (f"The fly's memory of **{word}**. Edit `memory_scale` above (0 to 1) to weaken "
                "this memory; delete this note to make the fly forget the word.\n\n"
                "Back to [[Fly]].\n\n## Experiments\n")

    def apply_experiment(self, updated, request, trials: list, result: dict, glomeruli: dict,
                         model_params: dict | None = None) -> Path:
        """Write the word's memory + note, the experiment note and Fly.md. `updated` may be None."""
        memories = self.sync()
        now = datetime.now()
        extra: list[str] = []
        params = _plain(result.get("params", {}))
        cs, other = request.cs_plus, request.cs_minus
        name = (f"{now.strftime('%Y-%m-%d %H%M')} {request.preset.capitalize()} — "
                f"{self.slug(cs)} vs {self.slug(other) if other else 'air'}")
        exp_path, k = self._exp_dir / f"{name}.md", 1
        while exp_path.exists():
            k += 1
            exp_path = self._exp_dir / f"{name} ({k}).md"

        have = set(memories) | ({normalize_word(updated.word)} if updated is not None else set())
        links = [f"[[{self.slug(w)}|{w}]]" for w in (cs, other) if w and w in have]
        fm = {
            "protocol": request.preset, "words": {"cs_plus": cs, "cs_minus": other},
            "signal": params.get("signal"), "mode": params.get("mode", request.mode),
            "n": params.get("n"), "m": params.get("m"), "eta": params.get("eta"),
            "epsilon": params.get("epsilon"), "beta": params.get("beta"),
            "seeds": params.get("seed"), "model": MODEL_LABEL,
            "pi": result.get("pi"), "se": result.get("se"), "pi_vs_air": result.get("pi_vs_air"),
            "expected_pi": result.get("expected_pi"),
            "expected_pi_vs_air": result.get("expected_pi_vs_air"),
            "flagged_trials": result.get("flags", []),
            "params": {**params, "rate": _plain(model_params or {})},
            "date": now.isoformat(timespec="seconds"),
        }
        rows = ["| # | kind | word | signal | DAN Hz | flag |", "|---|---|---|---|---|---|"]
        for t in trials:
            dan = t.get("dan_hz")
            cells = [t.get("i"), t.get("kind"), t.get("word"), t.get("signal") or "",
                     "" if dan is None else f"{dan:.1f}", t.get("flag") or ""]
            rows.append("| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |")
        body = (f"{MODEL_LABEL}\n\n{result.get('interpretation', '')}\n\n" + "\n".join(rows) + "\n\n"
                + (("Words: " + ", ".join(links) + "\n\n") if links else "") + "Back to [[Fly]].\n")
        _atomic_text(exp_path, _note_text(fm, body))

        if updated is not None:
            word = normalize_word(updated.word)
            stem = self.slug(word)
            old = self._words.get(stem.casefold())
            leftovers = [p for p in (self._words_dir / f"{stem}.md", self._mem_dir / f"{stem}.npz")
                         if old is None and p.exists()]
            if leftovers:  # skipped by sync (bad note/npz): archive, never overwrite
                dest = self._archive_dir()
                for p in leftovers:
                    os.replace(p, dest / p.name)
                extra.append(f"previous memory of '{word}' archived")
            old_meta = old["meta"] if old else None
            pair = dict(old_meta["pairings"]) if old_meta else {"reward": 0, "punishment": 0, "extinction": 0}
            if params.get("signal") in ("reward", "punishment"):
                pair[params["signal"]] = int(pair.get(params["signal"], 0)) + int(params.get("n") or 0)
            pair["extinction"] = int(pair.get("extinction", 0)) + int(params.get("m") or 0)
            pi_air = float(result.get("pi_vs_air", 0.0))
            ts = now.isoformat(timespec="seconds")
            meta = {
                "word": word,
                "glomeruli": list(glomeruli.get(word, old_meta["glomeruli"] if old_meta else [])),
                "valence": _valence(pi_air), "pi_vs_air": pi_air, "pairings": pair,
                "first_learned": old_meta["first_learned"] if old_meta else ts,
                "last_updated": ts, "memory_file": f"Memory/{stem}.npz",
            }
            body_w = old["body"] if old else self._default_body(word)
            if f"[[{exp_path.stem}]]" not in body_w:
                body_w = body_w.rstrip("\n") + f"\n- [[{exp_path.stem}]]\n"
            scale = old["scale"] if old else min(1.0, max(0.0, float(updated.scale)))
            self._write_word(stem, meta, scale, np.asarray(updated.factors, dtype=np.float64), body_w)
            self._pending.discard(stem.casefold())
        for key in sorted(self._pending):  # restore user-edited app fields on the other words
            e = self._words.get(key)
            if e is not None:
                self._write_word(self.slug(e["meta"]["word"]), e["meta"], e["scale"], e["factors"], e["body"])
        self._pending.clear()
        self._write_fly()
        self.warnings += extra
        return exp_path

    def summary(self) -> list[dict]:
        self.sync()
        out = [{"word": e["meta"]["word"], "valence": e["meta"]["valence"],
                "pi_vs_air": e["meta"]["pi_vs_air"], "memory_scale": e["scale"],
                "glomeruli": e["meta"]["glomeruli"]} for e in self._words.values()]
        return sorted(out, key=lambda r: r["word"])

    def _write_fly(self) -> None:
        rows = self.summary()
        lines = ["---", "type: fly", f"words: {len(rows)}", "---", "# Fly", "",
                 "Words this fly has learned (edit a note's `memory_scale`, or delete it to forget).", ""]
        if rows:
            lines += ["| word | valence | PI vs air | scale |", "|---|---|---|---|"]
            lines += [f"| [[{self.slug(r['word'])}\\|{r['word']}]] | {r['valence']} | "
                      f"{r['pi_vs_air']:+.2f} | {r['memory_scale']:.2f} |" for r in rows]
        else:
            lines.append("No words learned yet.")
        lines += ["", "## Experiments", ""]
        if self._exp_dir.is_dir():
            lines += [f"- [[{p.stem}]]" for p in sorted(self._exp_dir.glob("*.md"), reverse=True)]
        _atomic_text(self.root / "Fly.md", "\n".join(lines) + "\n")

    # ----- the starter fly (scripts/build_starter_fly.py) -------------------------------------
    STARTER_PARTS = ("Words", "Memory", "Answers", "Experiments", "Fly.md")

    def is_empty(self) -> bool:
        """No learned word, no word memory and no trained answers (notes like Welcome.md don't count)."""
        return not (any(self._words_dir.glob("*.md")) or any(self._mem_dir.glob("*.npz"))
                    or (self.root / "Answers" / "answers.npz").exists())

    def seed_from(self, src: Path) -> bool:
        """Copy the starter fly into an empty vault; never replaces anything. True if it copied."""
        src = Path(src)
        if not (src / "Words").is_dir() or not self.is_empty():
            return False
        for name in self.STARTER_PARTS:
            part = src / name
            files = [part] if part.is_file() else sorted(p for p in part.rglob("*") if p.is_file())
            for f in files:
                dest = self.root / f.relative_to(src)
                if not dest.exists():  # e.g. an old Experiments/ note of the same name stays as it is
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)
        self._cache.clear()
        self._pending.clear()
        self._words = {}
        self.sync()
        return True

    def reset(self) -> Path:
        dest = self._archive_dir()
        for name in ("Words", "Memory", "Fly.md", "Answers"):  # Answers/: flybrain.answer_store
            src = self.root / name
            if src.exists():
                shutil.move(str(src), str(dest / name))
        self._cache.clear()
        self._pending.clear()
        self._words = {}
        return dest
