import numpy as np
import pytest

from flybrain.answer_store import AnswerStoreError, load, save
from flybrain.answers import AnswerItem
from flybrain.vault import Vault
from test_protocol import toy

ITEMS = [AnswerItem("หิว", "กิน", ("นอน", "บิน")), AnswerItem("ง่วง", "นอน", ("กิน",)),
         AnswerItem("กลัว", "บิน", ("กิน", "นอน"))]
RESULT = {"items": [{"cue": it.cue, "answer": it.answer, "wrong": list(it.wrong), "winner": w,
                     "counts": {o: (100 if o == w else 0) for o in it.options}, "n": 100,
                     "correct": w == it.answer}
                    for it, w in zip(ITEMS, ["กิน", "นอน", "กิน"])],
          "score": {"correct": 2, "total": 3}}
FACTORS = np.array([1.0, 0.5, 0.25, 0.75])
SYN = np.array([[1, 10], [1, 11], [2, 10], [2, 11]], dtype=np.int64)  # (pre, post) root IDs


def test_save_then_load_round_trips(tmp_path):
    save(tmp_path, ITEMS, FACTORS, RESULT, SYN)
    got = load(tmp_path, SYN)
    assert got["items"] == ITEMS
    assert np.allclose(got["factors"], FACTORS)
    assert got["result"] == RESULT
    assert len(got["trained"]) == 10  # YYYY-MM-DD


def test_markdown_lists_every_cue_and_score(tmp_path):
    md = save(tmp_path, ITEMS, FACTORS, RESULT, SYN)
    assert md == tmp_path / "Answers" / "Answers.md"
    text = md.read_text(encoding="utf-8")
    assert text.startswith("---\ntype: answers\n")
    assert "| หิว | กิน | นอน, บิน | กิน | 100 of 100 |" in text
    assert "| กลัว | บิน | กิน, นอน | กิน | 100 of 100 |" in text
    assert "2 of 3 right" in text
    assert "doesn't understand" in text


def test_load_missing_returns_none(tmp_path):
    assert load(tmp_path, SYN) is None


def test_load_corrupt_raises(tmp_path):
    (tmp_path / "Answers").mkdir()
    (tmp_path / "Answers" / "answers.npz").write_bytes(b"junk")
    with pytest.raises(AnswerStoreError):
        load(tmp_path, SYN)


def _old_format(tmp_path, factors):
    """answers.npz as written before 2026-11-21 evening: a full factors array, no root IDs."""
    import json
    meta = json.dumps({"items": [{"cue": "หิว", "answer": "กิน", "wrong": ["นอน", "บิน"]}],
                       "result": RESULT, "trained": "2026-11-21"}, ensure_ascii=False)
    (tmp_path / "Answers").mkdir(exist_ok=True)
    np.savez(tmp_path / "Answers" / "answers.npz", factors=np.asarray(factors, float), meta=np.array(meta))


def test_file_holds_only_changed_synapses(tmp_path):
    save(tmp_path, ITEMS, FACTORS, RESULT, SYN)
    with np.load(tmp_path / "Answers" / "answers.npz") as z:
        assert z["pre_root"].tolist() == [1, 2, 2] and z["post_root"].tolist() == [11, 10, 11]
        assert np.allclose(z["factor"], [0.5, 0.25, 0.75]) and "factors" not in z.files


def test_old_full_format_still_loads(tmp_path):
    _old_format(tmp_path, FACTORS)
    got = load(tmp_path, SYN)
    assert np.allclose(got["factors"], FACTORS) and got["items"][0].cue == "หิว"


def test_old_format_wrong_length_raises(tmp_path):
    _old_format(tmp_path, [1.0, 0.5])
    with pytest.raises(AnswerStoreError):
        load(tmp_path, SYN)


def test_unknown_synapse_pair_raises(tmp_path):
    save(tmp_path, ITEMS, FACTORS, RESULT, SYN)
    other = np.array([[1, 10], [1, 99], [2, 10], [2, 11]], dtype=np.int64)  # (1, 11) is gone
    with pytest.raises(AnswerStoreError, match="wiring"):
        load(tmp_path, other)


def test_answers_never_written_to_memory_folder(tmp_path):
    save(tmp_path, ITEMS, FACTORS, RESULT, SYN)
    assert not (tmp_path / "Memory").exists()


def test_reset_archives_answers(tmp_path):
    _, mc = toy()
    vault = Vault(tmp_path, mc)
    save(tmp_path, ITEMS, FACTORS, RESULT, SYN)
    dest = vault.reset()
    assert not (tmp_path / "Answers").exists()
    assert (dest / "Answers" / "answers.npz").exists()
    assert load(tmp_path, SYN) is None
