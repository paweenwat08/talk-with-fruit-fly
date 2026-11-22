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


# ----- train the fly to answer ---------------------------------------------------------------

from flybrain.answer_store import load as load_answers

ANSWER_ITEMS = [{"cue": "hungry", "answer": "eat", "wrong": ["sleep"]},
                {"cue": "sleepy", "answer": "sleep", "wrong": ["eat"]}]


def train_answers_job(lab, items=ANSWER_ITEMS):
    j = wait(lab, lab.start_answers(items))
    assert j["state"] == "done", j
    return j


def test_answers_job_trains_saves_and_scores(env):
    lab, sim, fly, vault = env
    jid = lab.start_answers(ANSWER_ITEMS)
    assert lab.job(jid)["total"] == 16
    j = wait(lab, jid)
    assert j["state"] == "done" and len(j["trials"]) == 16
    assert j["result"]["score"]["total"] == 2
    assert (vault.root / "Answers" / "answers.npz").exists()
    assert lab.answers()["score"] == j["result"]["score"]


def test_answers_job_failure_keeps_old_memory(env):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    before = load_answers(vault.root, lab.mcfg.syn_key)
    sim.fail_on = len(sim.calls) + 3
    j = wait(lab, lab.start_answers([{"cue": "scared", "answer": "fly", "wrong": ["eat"]}]))
    assert j["state"] == "failed"
    after = load_answers(vault.root, lab.mcfg.syn_key)
    assert after["items"] == before["items"]


def test_answers_validation_error_raises_before_queueing(env):
    lab, sim, fly, vault = env
    n = len(lab._jobs)
    with pytest.raises(ValueError):
        lab.start_answers([])
    assert len(lab._jobs) == n


def test_answer_for_finds_first_cue_any_case(env):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    res = lab.answer_for("Sleepy? are you HUNGRY")
    assert res["cue"] == "sleepy" and set(res["counts"]) == {"sleep", "eat"}


def test_answer_for_thai_cue_inside_longer_text(env):
    lab, sim, fly, vault = env
    train_answers_job(lab, [{"cue": "หิว", "answer": "กิน", "wrong": ["นอน"]}])
    res = lab.answer_for("หิวข้าวมั้ย")
    assert res["cue"] == "หิว" and set(res["counts"]) == {"กิน", "นอน"}


def test_answer_for_none_without_store_or_cue(env):
    lab, sim, fly, vault = env
    assert lab.answer_for("hungry?") is None
    train_answers_job(lab)
    assert lab.answer_for("hello there") is None


def test_answer_for_corrupt_store_is_none_and_answers_warns(env):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    (vault.root / "Answers" / "answers.npz").write_bytes(b"junk")
    assert lab.answer_for("hungry?") is None
    out = lab.answers()
    assert out["items"] == [] and "train the answers again" in out["warning"]


def test_chat_uses_old_memory_until_job_saves(env):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    old = lab.answer_for("hungry?")
    sim.gate.clear()
    jid = lab.start_answers([{"cue": "hungry", "answer": "fly", "wrong": ["swim", "run"]}])
    assert sim.waiting.wait(10)
    assert lab.answer_for("hungry?") == old  # cached: the new memory isn't saved yet
    sim.gate.set()
    assert wait(lab, jid)["state"] == "done"
    assert set(lab.answer_for("hungry?")["counts"]) == {"fly", "swim", "run"}


def test_reset_stops_answers(env):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    lab.reset()
    assert lab.answer_for("hungry?") is None
    assert lab.answers()["items"] == []


def test_answer_simulations_go_through_run_exclusive(env):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    before = fly.calls
    lab.answer_for("hungry?")
    assert fly.calls == before + 2


def test_answer_for_two_cues_at_same_position(env):
    lab, sim, fly, vault = env
    train_answers_job(lab, [{"cue": "หิว", "answer": "กิน", "wrong": ["นอน"]},
                            {"cue": "หิวน้ำ", "answer": "ดื่ม", "wrong": ["นอน"]}])
    res = lab.answer_for("หิวน้ำไหม")
    assert res["cue"] == "หิว"  # same position: the first trained question wins


# ----- the starter fly -------------------------------------------------------------------------

import shutil
from pathlib import Path


def make_starter(lab, vault, tmp_path):
    """A starter folder made like scripts/build_starter_fly.py: real jobs in a vault, then copied."""
    learn(lab, "treat")
    train_answers_job(lab)
    starter = tmp_path / "starter"
    for name in ("Words", "Memory", "Answers", "Experiments", "Fly.md"):
        src = vault.root / name
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, starter / name)
    lab.reset()
    return starter


def test_empty_vault_is_seeded(env, tmp_path):
    lab, sim, fly, vault = env
    starter = make_starter(lab, vault, tmp_path)
    fresh = Vault(tmp_path / "fresh", lab.mcfg)
    (fresh.root / ".obsidian").mkdir(parents=True)
    (fresh.root / "Welcome.md").write_text("hi", encoding="utf-8")
    (fresh.root / "Archive" / "old").mkdir(parents=True)
    assert fresh.is_empty()
    assert fresh.seed_from(starter) is True
    assert "treat" in fresh.sync()
    assert (fresh.root / "Answers" / "answers.npz").exists()
    assert (fresh.root / "Welcome.md").read_text(encoding="utf-8") == "hi"


def test_vault_with_memory_is_never_seeded(env, tmp_path):
    lab, sim, fly, vault = env
    starter = make_starter(lab, vault, tmp_path)
    learn(lab, "tree")
    assert not vault.is_empty()
    assert vault.seed_from(starter) is False
    assert set(vault.sync()) == {"tree"}


def test_answers_alone_make_a_vault_not_empty(env, tmp_path):
    lab, sim, fly, vault = env
    train_answers_job(lab)
    assert not vault.is_empty()


def test_seed_from_missing_starter(env, tmp_path):
    lab, sim, fly, vault = env
    assert vault.seed_from(tmp_path / "nope") is False


def test_start_from_starter_archives_then_seeds(env, tmp_path):
    lab, sim, fly, vault = env
    starter = make_starter(lab, vault, tmp_path)
    lab.starter_dir = starter
    learn(lab, "tree")
    archive = lab.start_from_starter()
    assert (Path(archive) / "Words").exists()  # "tree" was archived, not deleted
    assert set(vault.sync()) == {"treat"}
    assert lab.answer_for("hungry?")["cue"] == "hungry"
    assert lab.memory()["starter_available"] is True


def test_start_from_starter_missing_raises(env, tmp_path):
    lab, sim, fly, vault = env
    lab.starter_dir = tmp_path / "nope"
    assert lab.memory()["starter_available"] is False
    with pytest.raises(FileNotFoundError):
        lab.start_from_starter()


def test_export_then_import_brings_the_fly_back(env):
    lab, sim, fly, vault = env
    learn(lab, "treat")
    data = lab.export_zip()
    lab.reset()
    assert vault.sync() == {} or set(vault.sync()) == set()
    archive = lab.import_zip(data)
    assert set(vault.sync()) == {"treat"}
    assert archive  # the memory before the import was archived


def test_import_archives_current_memory(env):
    lab, sim, fly, vault = env
    learn(lab, "treat")
    data = lab.export_zip()
    lab.reset()
    learn(lab, "tree")
    archive = lab.import_zip(data)
    assert (Path(archive) / "Words").exists()  # "tree" was archived, not deleted
    assert set(vault.sync()) == {"treat"}


def test_import_bad_file_changes_nothing(env):
    lab, sim, fly, vault = env
    learn(lab, "treat")
    with pytest.raises(ValueError):
        lab.import_zip(b"not a zip")
    assert set(vault.sync()) == {"treat"}
