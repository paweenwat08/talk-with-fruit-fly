"""Trained answers in the vault: <vault>/Answers/answers.npz (synapse factors + the training list
and last self-test) and Answers/Answers.md (readable in Obsidian). Never under Memory/, which the
vault reads as learned words. Vault.reset() archives the folder."""
import io
import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np

from flybrain.answers import AnswerItem
from flybrain.vault import _atomic, _atomic_text

FOLDER = "Answers"
NPZ = "answers.npz"
NOTE = "Answers.md"


class AnswerStoreError(Exception):
    """answers.npz exists but can't be used (corrupt, or made for other wiring)."""


def _note(items, result: dict, trained: str) -> str:
    rows = {r["cue"]: r for r in result.get("items", [])}
    lines = ["---", "type: answers", f"questions: {len(items)}", f"trained: {trained}", "---",
             "# Trained answers", "",
             "The fly memorises these pairs; it doesn't understand them. About 10 questions is its limit.", "",
             "| cue | answer | wrong | fly's answer | votes |", "|---|---|---|---|---|"]
    for it in items:
        r = rows.get(it.cue, {})
        winner = r.get("winner", "")
        votes = f"{r['counts'].get(winner, 0)} of {r['n']}" if r.get("counts") else ""
        lines.append(f"| {it.cue} | {it.answer} | {', '.join(it.wrong)} | {winner} | {votes} |")
    score = result.get("score") or {}
    lines += ["", f"{score.get('correct', 0)} of {score.get('total', len(items))} right · trained {trained}"]
    return "\n".join(lines) + "\n"


def save(root: Path, items, factors: np.ndarray, result: dict) -> Path:
    folder = Path(root) / FOLDER
    trained = date.today().isoformat()
    meta = json.dumps({"items": [{"cue": it.cue, "answer": it.answer, "wrong": list(it.wrong)} for it in items],
                       "result": result, "trained": trained}, ensure_ascii=False)
    buf = io.BytesIO()
    np.savez(buf, factors=np.asarray(factors, dtype=np.float64), meta=np.array(meta))
    _atomic(folder / NPZ, lambda f: f.write(buf.getvalue()))
    note = folder / NOTE
    _atomic_text(note, _note(items, result, trained))
    return note


def load(root: Path, n_syn: int) -> dict | None:
    path = Path(root) / FOLDER / NPZ
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            factors = np.array(z["factors"], dtype=np.float64)
            meta = json.loads(str(z["meta"]))
        items = [AnswerItem(e["cue"], e["answer"], tuple(e["wrong"])) for e in meta["items"]]
        result, trained = meta["result"], meta["trained"]
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as e:
        raise AnswerStoreError(f"{FOLDER}/{NPZ} can't be read ({type(e).__name__}); train the answers again") from e
    if factors.shape != (n_syn,):
        raise AnswerStoreError(f"{FOLDER}/{NPZ} doesn't match this brain's wiring; train the answers again")
    return {"items": items, "factors": factors, "result": result, "trained": trained}
