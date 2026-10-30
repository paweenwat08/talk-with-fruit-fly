import os
import time

import numpy as np
import pytest
import yaml

from flybrain.memory import WordMemory
from flybrain.protocol import ProtocolRequest
from flybrain.vault import MODEL_LABEL, Vault
from test_plasticity import toy

RATE = {"theta": 1.5, "g_apl": 2.0, "b_hz": 12.0, "w0": 0.3, "noise_sd": 0.1, "kc_scale_hz": 10.0}


@pytest.fixture
def vault(tmp_path):
    _, mc = toy()
    return Vault(tmp_path / "v", mc)


def run(v, word="tree", other=None, factors=(0.5, 1.0, 0.8), pi_air=0.4, scale=1.0, preset="appetitive"):
    req = ProtocolRequest(preset, word, other).validate()
    result = {"pi": pi_air, "se": 0.05, "pi_vs_air": pi_air, "expected_pi": 0.3,
              "expected_pi_vs_air": 0.3, "flags": [1], "interpretation": f"Flies approached '{word}'",
              "params": {"eta": 0.5, "epsilon": 0.2, "beta": 3.0, "odor_rate_hz": 1, "dan_rate_hz": 5,
                         "mode": "optogenetic", "signal": "reward", "n": 6, "m": 0, "seed": 7}}
    trials = [{"i": 0, "kind": "pair", "word": word, "signal": "reward", "dan_hz": 5.0, "flag": None},
              {"i": 1, "kind": "test", "word": word, "signal": None, "dan_hz": None, "flag": "weak_dopamine"}]
    return v.apply_experiment(WordMemory(req.cs_plus, np.array(factors), scale), req, trials, result,
                              {req.cs_plus: ["DM1", "DM2", "VA1d"]}, model_params=RATE)


def fm_of(path):
    return yaml.safe_load(path.read_text(encoding="utf-8").split("---\n")[1])


def test_roundtrip(vault):
    path = run(vault)
    mem = Vault(vault.root, vault.mcfg).sync()
    assert np.allclose(mem["tree"].factors, [0.5, 1.0, 0.8]) and mem["tree"].scale == 1.0
    assert path.exists() and (vault.root / "Fly.md").exists()
    note_path = vault.root / "Words/tree.md"
    note = note_path.read_text(encoding="utf-8")
    fm = fm_of(note_path)
    assert fm["valence"] == "approach" and fm["glomeruli"] == ["DM1", "DM2", "VA1d"]
    assert fm["pairings"] == {"reward": 6, "punishment": 0, "extinction": 0}
    assert fm["memory_file"] == "Memory/tree.npz" and fm["memory_scale"] == 1.0
    assert "[[Fly]]" in note and f"[[{path.stem}]]" in note
    z = np.load(vault.root / "Memory/tree.npz")
    assert z["factor"].tolist() == [0.5, 0.8] and len(z["pre_root"]) == 2


def test_slug_windows_safe(tmp_path):
    words = ["what?", "con", "a/b", "tree.", "ต้นไม้", "com1", "x ", "a%2Fb", "a:b"]
    slugs = [Vault.slug(w) for w in words]
    assert len(set(slugs)) == len(words)
    for s in slugs:
        assert not set('<>:"/\\|?*') & set(s) and s[-1] not in ". "
        (tmp_path / f"{s}.md").write_text("x", encoding="utf-8")
        assert (tmp_path / f"{s}.md").exists()
    assert Vault.slug("con") != "con"


def test_same_word_forms_one_note(vault):
    run(vault, "Tree ")
    run(vault, "TREE.")
    assert [p.name for p in (vault.root / "Words").glob("*.md")] == ["tree.md"]
    assert len(vault.sync()) == 1


def test_delete_note_archives_npz(vault):
    run(vault)
    (vault.root / "Words/tree.md").unlink()
    assert vault.sync() == {}
    assert not (vault.root / "Memory/tree.npz").exists()
    assert list((vault.root / "Archive").glob("*/tree.npz"))


def _edit(vault, fn):
    p = vault.root / "Words/tree.md"
    _, fm, body = p.read_text(encoding="utf-8").split("---\n", 2)
    d = yaml.safe_load(fm)
    fn(d)
    p.write_text("---\n" + yaml.safe_dump(d, allow_unicode=True, sort_keys=False) + "---\n" + body,
                 encoding="utf-8")
    t = time.time() + 5
    os.utime(p, (t, t))


def test_memory_scale_edit_applies(vault):
    run(vault)
    assert vault.sync()["tree"].scale == 1.0
    _edit(vault, lambda d: d.update(memory_scale=0.25))
    assert vault.sync()["tree"].scale == 0.25 and vault.warnings == []


@pytest.mark.parametrize("val,want", [("abc", 1.0), (2, 1.0), (-1, 0.0), (None, 1.0)])
def test_bad_memory_scale_clamped(vault, val, want):
    run(vault)
    if val is None:
        _edit(vault, lambda d: d.pop("memory_scale"))
    else:
        _edit(vault, lambda d: d.update(memory_scale=val))
    assert vault.sync()["tree"].scale == want
    assert any("memory_scale" in w for w in vault.warnings)


def test_app_fields_restored(vault):
    run(vault)
    _edit(vault, lambda d: d.update(valence="avoid"))
    vault.sync()
    assert any("valence" in w and "restored" in w for w in vault.warnings)
    run(vault, "tree")
    assert fm_of(vault.root / "Words/tree.md")["valence"] == "approach"


def test_malformed_note_warns(vault):
    run(vault)
    run(vault, "fern")
    p = vault.root / "Words/tree.md"
    p.write_text("no frontmatter here", encoding="utf-8")
    mem = vault.sync()
    assert "fern" in mem and "tree" not in mem
    assert any("tree" in w and "malformed" in w for w in vault.warnings)
    p.write_text("---\nword: [unclosed\n---\n", encoding="utf-8")
    t = time.time() + 9
    os.utime(p, (t, t))
    vault.sync()
    assert any("malformed" in w for w in vault.warnings)


def test_mismatched_npz_refused(vault):
    run(vault)
    np.savez(vault.root / "Memory/tree.npz", pre_root=np.array([1]), post_root=np.array([2]),
             factor=np.array([0.5]))
    assert vault.sync() == {}
    assert any("tree.npz" in w and "match" in w for w in vault.warnings)
    (vault.root / "Memory/tree.npz").write_bytes(b"garbage")
    assert vault.sync() == {} and any("unreadable" in w for w in vault.warnings)


def test_atomic_write_no_partial(vault, monkeypatch):
    run(vault)
    before = (vault.root / "Words/tree.md").read_bytes()
    before_npz = (vault.root / "Memory/tree.npz").read_bytes()

    def boom(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        run(vault, factors=(0.1, 1.0, 0.1))
    assert (vault.root / "Words/tree.md").read_bytes() == before
    assert (vault.root / "Memory/tree.npz").read_bytes() == before_npz
    assert not list(vault.root.rglob("*.tmp"))


def test_reset_archives(vault):
    run(vault)
    dest = vault.reset()
    assert (dest / "Words/tree.md").exists() and (dest / "Memory/tree.npz").exists()
    assert (dest / "Fly.md").exists()
    assert not (vault.root / "Words").exists() and vault.sync() == {}


def test_welcome_untouched(vault):
    vault.root.mkdir(parents=True)
    w = vault.root / "Welcome.md"
    w.write_text("mine", encoding="utf-8")
    run(vault)
    vault.reset()
    assert w.read_text(encoding="utf-8") == "mine"


def test_apply_experiment_resyncs_first(vault):
    run(vault, "fern")
    run(vault, "tree")
    vault.sync()
    (vault.root / "Words/fern.md").unlink()
    run(vault, "tree")
    assert not (vault.root / "Words/fern.md").exists() and not (vault.root / "Memory/fern.npz").exists()
    assert list((vault.root / "Archive").glob("*/fern.npz"))


def test_experiment_note_has_model_notice(vault):
    path = run(vault, "tree", "fern")
    text = path.read_text(encoding="utf-8")
    assert MODEL_LABEL in text.split("---\n", 2)[2].splitlines()
    fm = fm_of(path)
    assert fm["params"]["rate"] == RATE and fm["params"]["eta"] == 0.5
    assert fm["expected_pi_vs_air"] == 0.3 and fm["flagged_trials"] == [1]
    assert path.name.endswith(" — tree vs fern.md") and "Appetitive" in path.name
    assert run(vault, "tree", "fern").name != path.name


def test_summary(vault):
    run(vault)
    assert vault.summary() == [{"word": "tree", "valence": "approach", "pi_vs_air": 0.4,
                                "memory_scale": 1.0, "glomeruli": ["DM1", "DM2", "VA1d"]}]


def test_training_skipped_word_archives_old_files(vault):
    run(vault)
    np.savez(vault.root / "Memory/tree.npz", pre_root=np.array([1]), post_root=np.array([2]),
             factor=np.array([0.5]))
    run(vault)
    assert any("archived" in w and "tree" in w for w in vault.warnings)
    assert list((vault.root / "Archive").glob("*/tree.npz"))
    assert "tree" in Vault(vault.root, vault.mcfg).sync()
    # malformed note
    (vault.root / "Words/tree.md").write_text("junk", encoding="utf-8")
    run(vault)
    assert list((vault.root / "Archive").glob("*/tree.md"))
    assert Vault(vault.root, vault.mcfg).sync()["tree"].scale == 1.0


def test_concurrent_scale_edit_kept(vault):
    run(vault)
    vault.sync()
    _edit(vault, lambda d: d.update(memory_scale=0.3))
    run(vault)
    assert fm_of(vault.root / "Words/tree.md")["memory_scale"] == 0.3


def test_bom_note_parsed(vault):
    run(vault)
    p = vault.root / "Words/tree.md"
    p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
    assert "tree" in vault.sync() and vault.warnings == []


def test_unquoted_dates_no_spurious_warning(vault):
    run(vault)
    p = vault.root / "Words/tree.md"
    text = p.read_text(encoding="utf-8")
    import re
    p.write_text(re.sub(r"'(\d{4}-\d\d-\d\dT[\d:]+)'", r"\1", text), encoding="utf-8")
    t = time.time() + 5
    os.utime(p, (t, t))
    assert "tree" in vault.sync() and vault.warnings == []


def test_archive_failure_warns_not_aborts(vault, monkeypatch):
    run(vault)
    run(vault, "fern")
    (vault.root / "Words/tree.md").unlink()

    def boom(*a, **k):
        raise OSError("locked")

    monkeypatch.setattr(os, "replace", boom)
    mem = vault.sync()
    assert "fern" in mem and any("could not be archived" in w for w in vault.warnings)


def test_case_rename_does_not_archive(vault):
    run(vault)
    p = vault.root / "Words/tree.md"
    p.rename(vault.root / "Words/Tree.md")
    vault.sync()
    assert (vault.root / "Memory/tree.npz").exists() and not (vault.root / "Archive").exists()


def test_missing_scale_filled_on_write(vault):
    run(vault)
    _edit(vault, lambda d: d.pop("memory_scale"))
    vault.sync()
    run(vault, "fern")
    assert fm_of(vault.root / "Words/tree.md")["memory_scale"] == 1.0
    vault.sync()
    assert vault.warnings == []
