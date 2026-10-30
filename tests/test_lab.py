import os
import threading
import time

import pytest
import yaml

from flybrain.lab import LabService
from flybrain.models import SimSettings
from flybrain.protocol import ProtocolRequest, SameWordError
from flybrain.vault import Vault
from test_protocol import Stub, toy


class Fly:
    """Stands in for FlyService: one lock, counts wrapped calls."""

    def __init__(self):
        self.lock = threading.Lock()
        self.calls = 0

    def run_exclusive(self, fn):
        with self.lock:
            self.calls += 1
            return fn()


class Gated(Stub):
    """Stub whose calls block while `gate` is clear (after `armed` is set)."""

    def __init__(self, fail_on=None):
        super().__init__(fail_on)
        self.gate = threading.Event()
        self.gate.set()
        self.waiting = threading.Event()

    def __call__(self, weights, inputs, settings):
        if not self.gate.is_set():
            self.waiting.set()
            assert self.gate.wait(10)
        return super().__call__(weights, inputs, settings)


@pytest.fixture
def env(tmp_path):
    w, mc = toy()
    sim = Gated()
    fly = Fly()
    vault = Vault(tmp_path / "vault", mc)
    lab = LabService(w, mc, vault, fly, None, SimSettings(seed=1), simulate_fn=sim,
                     model_params={"w0": 1.0})
    return lab, sim, fly, vault


def wait(lab, jid, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        j = lab.job(jid)
        if j["state"] in ("done", "failed"):
            return j
        time.sleep(0.01)
    raise AssertionError(f"job {jid} did not finish: {lab.job(jid)}")


def learn(lab, word="treat", other=None, preset="appetitive"):
    j = wait(lab, lab.start(ProtocolRequest(preset, word, other), "memory"))
    assert j["state"] == "done", j
    return j


def test_job_lifecycle_fresh_no_vault_write(env):
    lab, sim, fly, vault = env
    jid = lab.start(ProtocolRequest("appetitive", "Treat", "tree"), "fresh")
    j = wait(lab, jid)
    assert j["state"] == "done" and j.get("error") is None
    assert isinstance(j["result"]["pi"], float) and "interpretation" in j["result"]
    assert [t["kind"] for t in j["trials"]][:2] == ["pair", "cs_minus"]
    assert j.get("vault_note") is None
    assert not vault.root.exists()
    assert fly.calls == len(sim.calls) > 0  # every simulation went through run_exclusive


def test_start_validates(env):
    lab = env[0]
    with pytest.raises(SameWordError):
        lab.start(ProtocolRequest("appetitive", "tree", "Tree!"), "fresh")
    with pytest.raises(ValueError):
        lab.start(ProtocolRequest("appetitive", "!!!"), "fresh")
    with pytest.raises(ValueError):
        lab.start(ProtocolRequest("appetitive", "tree"), "sometimes")
    with pytest.raises(KeyError):
        lab.job("nope")


def test_job_memory_mode_writes(env):
    lab, sim, fly, vault = env
    j = learn(lab, "treat", "tree")
    assert os.path.exists(j["vault_note"])
    assert (vault.root / "Words/treat.md").exists() and (vault.root / "Memory/treat.npz").exists()
    mem = lab.memory()
    assert [w["word"] for w in mem["words"]] == ["treat"] and mem["warnings"] == []
    # a second memory run starts from the stored memory (factors keep moving)
    learn(lab, "treat", "tree")
    assert yaml.safe_load((vault.root / "Words/treat.md").read_text(encoding="utf-8")
                          .split("---\n")[1])["pairings"]["reward"] == 12


def test_jobs_sequential(env):
    lab, sim, fly, vault = env
    sim.gate.clear()
    first = lab.start(ProtocolRequest("appetitive", "treat"), "fresh")
    assert sim.waiting.wait(5)
    second = lab.start(ProtocolRequest("aversive", "tree"), "fresh")
    time.sleep(0.1)
    assert lab.job(first)["state"] == "running"
    assert lab.job(second)["state"] == "queued"
    sim.gate.set()
    assert wait(lab, first)["state"] == "done"
    assert wait(lab, second)["state"] == "done"


def test_failed_job_no_write(env):
    lab, sim, fly, vault = env
    sim.fail_on = 2
    j = wait(lab, lab.start(ProtocolRequest("appetitive", "treat"), "memory"))
    assert j["state"] == "failed" and "boom" in j["error"]
    assert j.get("result") is None and j.get("vault_note") is None
    assert not (vault.root / "Words").exists() and not (vault.root / "Experiments").exists()


def test_memories_for_word_boundary(env):
    lab = env[0]
    learn(lab, "treat")
    assert lab.memories_for("treats are nice") == []
    out = lab.memories_for("I love TREAT!")
    assert [m["word"] for m in out] == ["treat"]
    assert set(out[0]) == {"word", "valence", "pi_vs_air"}
    assert out[0]["valence"] in ("approach", "avoid", "neutral")


def test_memories_for_thai_substring(env):
    lab = env[0]
    learn(lab, "น้ำตาล")
    assert [m["word"] for m in lab.memories_for("นี่น้ำตาลจ้า")] == ["น้ำตาล"]


def test_memories_for_at_most_three_in_text_order(env):
    lab = env[0]
    for w in ("a1", "b2", "c3", "d4"):
        learn(lab, w)
    assert [m["word"] for m in lab.memories_for("d4 c3 b2 a1")] == ["d4", "c3", "b2"]


def test_memories_for_skips_scale_zero(env):
    lab, sim, fly, vault = env
    learn(lab, "treat")
    p = vault.root / "Words/treat.md"
    p.write_text(p.read_text(encoding="utf-8").replace("memory_scale: 1.0", "memory_scale: 0"),
                 encoding="utf-8")
    t = time.time() + 5
    os.utime(p, (t, t))
    assert lab.memories_for("treat") == []


def test_memories_cache_invalidated_after_job(env):
    lab, sim, fly, vault = env
    learn(lab, "treat")
    lab.memories_for("treat")
    n = len(sim.calls)
    lab.memories_for("a treat")
    assert len(sim.calls) == n  # cached
    learn(lab, "treat")
    m = len(sim.calls)
    lab.memories_for("treat")
    assert len(sim.calls) > m  # memory changed: recomputed
    lab.reset()
    assert lab.memories_for("treat") == []


def test_vault_edit_during_job_kept(env):
    lab, sim, fly, vault = env
    learn(lab, "apple")
    sim.gate.clear()
    jid = lab.start(ProtocolRequest("appetitive", "tree"), "memory")
    assert sim.waiting.wait(5)
    p = vault.root / "Words/apple.md"
    _, fm, body = p.read_text(encoding="utf-8").split("---\n", 2)
    d = yaml.safe_load(fm)
    d["memory_scale"] = 0
    p.write_text("---\n" + yaml.safe_dump(d, allow_unicode=True, sort_keys=False) + "---\n" + body,
                 encoding="utf-8")
    t = time.time() + 5
    os.utime(p, (t, t))
    sim.gate.set()
    assert wait(lab, jid)["state"] == "done"
    fm_after = yaml.safe_load(p.read_text(encoding="utf-8").split("---\n")[1])
    assert fm_after["memory_scale"] == 0


def test_odor_and_reset(env):
    lab, sim, fly, vault = env
    out = lab.odor("  Treat ")
    assert out["word"] == "treat" and len(out["glomeruli"]) == 3
    with pytest.raises(ValueError):
        lab.odor("???")
    learn(lab, "treat")
    path = lab.reset()
    assert os.path.isdir(path) and lab.memory()["words"] == []
