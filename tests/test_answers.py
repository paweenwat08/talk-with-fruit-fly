import numpy as np
import pytest

from flybrain.answers import EPOCHS, MAX_ITEMS, AnswerItem, answer, parse_items, self_test, total_trials, train_answers
from flybrain.models import SimSettings
from test_protocol import PAM, PPL1, Stub, toy

ITEMS = [AnswerItem("hungry", "eat", ("sleep",)), AnswerItem("sleepy", "sleep", ("eat",))]


def test_limits():
    assert MAX_ITEMS == 10 and EPOCHS == 4


def test_parse_normalises_and_builds_options():
    [it] = parse_items([{"cue": " Hungry? ", "answer": "Eat", "wrong": ["sleep", "fly"]}])
    assert it == AnswerItem("hungry", "eat", ("sleep", "fly"))
    assert it.options == ("eat", "sleep", "fly")


@pytest.mark.parametrize("raw,msg", [
    ([], "at least 1"),
    ([{"cue": f"c{i}", "answer": "a", "wrong": ["b"]} for i in range(11)], "at most 10"),
    ([{"cue": "c", "answer": "a", "wrong": []}], "1 to 3 wrong"),
    ([{"cue": "c", "answer": "a", "wrong": ["b", "c2", "d", "e"]}], "1 to 3 wrong"),
    ([{"cue": "c", "answer": "กิน", "wrong": [" กิน!"]}], "different"),
    ([{"cue": "c", "answer": "c", "wrong": ["b"]}], "cue"),
    ([{"cue": "Hungry", "answer": "a", "wrong": ["b"]}, {"cue": "hungry", "answer": "x", "wrong": ["y"]}], "twice"),
    ([{"cue": "!!", "answer": "a", "wrong": ["b"]}], "word"),
    ([{"cue": "c", "answer": "a"}], "1 to 3 wrong"),
    (["not a dict"], "word"),
])
def test_parse_rejects(raw, msg):
    with pytest.raises(ValueError, match=msg):
        parse_items(raw)


def test_total_trials():
    assert total_trials(ITEMS) == EPOCHS * 4


def test_train_runs_every_pair_each_epoch_with_right_signal():
    w, mc = toy()
    stub, seen = Stub(), []
    train_answers(ITEMS, w, mc, stub, SimSettings(seed=1), on_trial=seen.append)
    assert len(seen) == len(stub.calls) == total_trials(ITEMS) == 16
    assert [t["i"] for t in seen] == list(range(16))
    for it in ITEMS:
        for opt in it.options:
            hits = [t for t in seen if (t["cue"], t["option"]) == (it.cue, opt)]
            assert len(hits) == EPOCHS
            assert {t["signal"] for t in hits} == {"reward" if opt == it.answer else "punishment"}
    for t, inputs in zip(seen, stub.inputs):
        assert (PAM in inputs) == (t["signal"] == "reward")
        assert (PPL1 in inputs) == (t["signal"] == "punishment")


def test_train_starts_from_ones_and_is_reproducible():
    w, mc = toy()
    a = train_answers(ITEMS, w, mc, Stub(), SimSettings(seed=1))
    b = train_answers(ITEMS, w, mc, Stub(), SimSettings(seed=1))
    assert a.shape == (len(mc.syn_pos),)
    assert np.array_equal(a, b)
    assert not np.allclose(a, 1.0)


def test_answer_counts_sum_to_test_trials_and_winner_is_max():
    w, mc = toy()
    f = train_answers(ITEMS, w, mc, Stub(), SimSettings(seed=1))
    res = answer("hungry", ("eat", "sleep"), w, mc, f, Stub(), SimSettings(seed=1))
    assert res["cue"] == "hungry"
    assert set(res["counts"]) == {"eat", "sleep"}
    assert sum(res["counts"].values()) == res["n"] == mc.params["test_trials"]
    assert res["winner"] == max(("eat", "sleep"), key=lambda o: res["counts"][o])


def test_single_option_takes_every_vote():
    w, mc = toy()
    res = answer("hungry", ("eat",), w, mc, np.ones(len(mc.syn_pos)), Stub(), SimSettings(seed=1))
    assert res["winner"] == "eat" and res["counts"] == {"eat": mc.params["test_trials"]}


def test_answer_is_deterministic_for_same_cue_and_memory():
    w, mc = toy()
    f = train_answers(ITEMS, w, mc, Stub(), SimSettings(seed=1))
    args = ("hungry", ("eat", "sleep"), w, mc, f)
    assert answer(*args, Stub(), SimSettings(seed=1)) == answer(*args, Stub(), SimSettings(seed=1))


def test_answer_uses_cue_and_option_odors():
    from flybrain.odor import odor_inputs
    w, mc = toy()
    stub = Stub()
    answer("hungry", ("eat", "sleep"), w, mc, np.ones(len(mc.syn_pos)), stub, SimSettings(seed=1))
    assert len(stub.calls) == 2
    for opt, inputs in zip(("eat", "sleep"), stub.inputs):
        for row in {**odor_inputs("hungry", mc), **odor_inputs(opt, mc)}:
            assert row in inputs


def test_self_test_scores_items():
    w, mc = toy()
    f = train_answers(ITEMS, w, mc, Stub(), SimSettings(seed=1))
    out = self_test(ITEMS, w, mc, f, Stub(), SimSettings(seed=1))
    assert out["score"]["total"] == 2
    assert out["score"]["correct"] == sum(r["correct"] for r in out["items"])
    for r, it in zip(out["items"], ITEMS):
        assert (r["cue"], r["answer"], r["wrong"]) == (it.cue, it.answer, list(it.wrong))
        assert r["correct"] == (r["winner"] == it.answer)


def test_each_fly_gives_its_own_brains_top_answer(monkeypatch):
    # no walking noise (beta) in answering: fly i picks the option with its highest MBON drive
    import flybrain.answers as qa
    w, mc = toy()
    fake = iter([np.array([10.0, 10.0, 10.0]), np.array([11.0, 9.0, 11.0])])
    monkeypatch.setattr(qa.tmaze, "drive", lambda trial_hz, mcfg: next(fake))
    res = answer("hungry", ("eat", "sleep"), w, mc, np.ones(len(mc.syn_pos)), Stub(), SimSettings(seed=1))
    assert res["counts"] == {"eat": 1, "sleep": 2} and res["winner"] == "sleep" and res["n"] == 3


def test_small_but_consistent_margin_wins_every_fly(monkeypatch):
    # the real model's trained margin (~30) is tiny next to 1/beta; it must still win every fly
    import flybrain.answers as qa
    w, mc = toy()
    mc.params["beta"] = 0.001
    fake = iter([np.full(100, 530.0), np.full(100, 500.0)])
    monkeypatch.setattr(qa.tmaze, "drive", lambda trial_hz, mcfg: next(fake))
    res = answer("hungry", ("eat", "sleep"), w, mc, np.ones(len(mc.syn_pos)), Stub(), SimSettings(seed=1))
    assert res["counts"] == {"eat": 100, "sleep": 0}


@pytest.mark.parametrize("field", ["cue", "answer", "wrong"])
def test_parse_rejects_spaces_inside_a_word(field):
    # Thai rarely uses commas: "นอน บิน" must not become one silent option
    raw = {"cue": "หิว", "answer": "กิน", "wrong": ["นอน"]}
    raw[field] = ["นอน บิน"] if field == "wrong" else "กิน ข้าว"
    with pytest.raises(ValueError, match="one word"):
        parse_items([raw])
