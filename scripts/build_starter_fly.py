"""Build starter/ : the fly people get when their vault is empty (copied in by the server).

Everything in it is learned by the Lab's real rate model, with fixed seeds, in a temporary vault:
  words   honey = reward, smoke = punishment, น้ำผึ้ง = reward, ควัน = punishment
  answers หิว→กิน, ง่วง→นอน, กลัว→บิน, hungry→eat, sleepy→sleep, scared→fly
It refuses to write unless every trained answer comes out right.
Needs the built brain weights. Run: .venv/Scripts/python scripts/build_starter_fly.py
"""
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp(prefix="starter-fly-"))
os.environ["FLYBRAIN_VAULT"] = str(TMP / "vault")  # never the person's real vault

from flybrain import api  # noqa: E402
from flybrain.channels import load_config  # noqa: E402
from flybrain.protocol import ProtocolRequest  # noqa: E402
from flybrain.weights import load_weights  # noqa: E402

OUT = ROOT / "starter"
WORDS = [("appetitive", "honey", "smoke"), ("aversive", "smoke", "honey"),
         ("appetitive", "น้ำผึ้ง", "ควัน"), ("aversive", "ควัน", "น้ำผึ้ง")]
ANSWERS = [{"cue": "หิว", "answer": "กิน", "wrong": ["นอน", "บิน"]},
           {"cue": "ง่วง", "answer": "นอน", "wrong": ["กิน", "บิน"]},
           {"cue": "กลัว", "answer": "บิน", "wrong": ["กิน", "นอน"]},
           {"cue": "hungry", "answer": "eat", "wrong": ["sleep", "fly"]},
           {"cue": "sleepy", "answer": "sleep", "wrong": ["eat", "fly"]},
           {"cue": "scared", "answer": "fly", "wrong": ["eat", "sleep"]}]


class OneAtATime:
    """Stands in for FlyService.run_exclusive (no chat runs here)."""

    def __init__(self):
        self._lock = threading.Lock()

    def run_exclusive(self, fn):
        with self._lock:
            return fn()


def wait(lab, job_id):
    while (job := lab.job(job_id))["state"] not in ("done", "failed"):
        time.sleep(0.5)
    if job["state"] == "failed":
        raise SystemExit(f"job failed: {job['error']}")
    return job


def main():
    if OUT.exists() and (OUT / "Words").exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists; pass --force to rebuild it")
    weights = load_weights(api.WEIGHTS_NPZ, api.NEURON_INDEX)
    config = load_config(api.CHANNELS_YAML, weights.index_of)
    api.STARTER_DIR = TMP / "no-starter"  # build from an empty fly, not an older starter
    lab = api._build_lab(weights, config, OneAtATime())
    for preset, word, other in WORDS:
        job = wait(lab, lab.start(ProtocolRequest(preset, word, other), "memory"))
        print(ascii(f"{preset} '{word}' vs '{other}': PI {job['result']['pi']:+.2f}"), flush=True)
    job = wait(lab, lab.start_answers(ANSWERS))
    score = job["result"]["score"]
    for r in job["result"]["items"]:
        print(ascii(f"  {r['cue']} -> {r['winner']} ({r['counts'][r['winner']]}/{r['n']})"), flush=True)
    if score["correct"] != score["total"]:
        raise SystemExit(f"answers {score['correct']}/{score['total']}: not writing a starter that answers wrong")
    vault = Path(os.environ["FLYBRAIN_VAULT"])
    if OUT.exists():
        shutil.rmtree(OUT)
    for name in ("Words", "Memory", "Answers", "Experiments", "Fly.md"):
        src = vault / name
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, OUT / name)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {OUT} ({size / 1e3:.0f} kB); answers {score['correct']}/{score['total']}")
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
