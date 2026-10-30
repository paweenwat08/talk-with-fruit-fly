import zlib

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from flybrain.memory import WordMemory, effective_weights
from flybrain.memory_config import MemoryConfig
from flybrain.models import Channel, Config, FiringRates, SimSettings, Weights
from flybrain.protocol import ProtocolRequest, SameWordError, _interpretation, arm_seeds, run_protocol
from flybrain.protocol import test_preference as tpref

# rows: 0-3 uniglomerular PN (glomeruli g0..g3), 4-5 KC, 6 MBON (+1, PAM), 7 MBON (-1, PPL1),
#       8 PAM, 9 PPL1, 10 sugar GRN, 11 bitter GRN
N = 12
PAM, PPL1 = 8, 9
KC_HZ = 50.0
BG_HZ = 5.0  # MBON background (spec §14.3)
MBONS = [6, 7]


def toy():
    dense = np.zeros((N, N), dtype=np.float32)
    for kc in (4, 5):
        dense[kc, 6] = 3
        dense[kc, 7] = 2
    dense[PAM, 6] = 5
    dense[PPL1, 7] = 5
    m = csr_matrix(dense)
    m.sort_indices()
    ids = np.arange(1000, 1000 + N, dtype=np.int64)
    w = Weights(m, ids, ["PN"] * 4 + ["KC"] * 2 + ["MBON"] * 2 + ["PAM", "PPL1", "GRN", "GRN"],
                {int(r): i for i, r in enumerate(ids)})
    syn_pre, syn_post = np.array([4, 4, 5, 5]), np.array([6, 7, 6, 7])
    pos = []
    for a, b in zip(syn_pre, syn_post):
        lo, hi = m.indptr[a], m.indptr[a + 1]
        pos.append(lo + int(np.where(m.indices[lo:hi] == b)[0][0]))
    mc = MemoryConfig(
        glomeruli=["g0", "g1", "g2", "g3"], pn_rows={f"g{i}": np.array([i]) for i in range(4)},
        kc_rows=np.array([4, 5]), mbon_rows=np.array([6, 7]),
        pam_rows=np.array([PAM]), ppl1_rows=np.array([PPL1]),
        mbon_sign=np.array([1, -1], dtype=np.int8),
        syn_pos=np.array(pos), syn_pre=syn_pre, syn_post=syn_post,
        syn_key=np.stack([ids[syn_pre], ids[syn_post]], axis=1),
        mbon_dans={6: (np.array([PAM]), np.array([5.0], dtype=np.float32)),
                   7: (np.array([PPL1]), np.array([5.0], dtype=np.float32))},
        params={"odor_rate_hz": 100.0, "kc_threshold_hz": 2.0, "dan_rate_hz": 200.0, "dan_ref_hz": 50.0,
                "dan_min_hz": 5.0, "eta": 0.5, "epsilon": 0.2, "floor": 0.05, "beta": 0.05,
                "test_trials": 10, "trial_ms": 1000.0, "mbon_background_hz": BG_HZ},
        natural={"reward": "sugar", "punishment": "bitter"},
    )
    return w, mc


def channels():
    def ch(cid, rid):
        return Channel(cid, cid, "", "", "", [rid], {"low": 1.0, "med": 2.0, "high": 3.0}, "test")
    return Config({"sugar": ch("sugar", 1010), "bitter": ch("bitter", 1011)}, {}, {})


class Stub:
    """Rate = input rate on each stimulated row, plus KC_HZ on every KC, plus
    seed-dependent per-trial noise on the MBONs (so results depend on the seed scheme)."""

    def __init__(self, fail_on=None):
        self.calls, self.fail_on, self.inputs = [], fail_on, []

    def __call__(self, weights, inputs, settings):
        self.calls.append((sorted(inputs), zlib.crc32(weights.matrix.data.tobytes()), settings))
        self.inputs.append(dict(inputs))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("boom")
        r = np.zeros(N)
        for k, v in inputs.items():
            r[k] += v
        r[[4, 5]] += KC_HZ
        trial = np.repeat(r[:, None], settings.trials, axis=1)
        trial[[6, 7]] += np.random.default_rng(settings.seed).random((2, settings.trials)) * 40
        return FiringRates(trial.mean(axis=1), np.zeros(N), trial.astype(np.float32))


def run(req, memories=None, stub=None, **kw):
    w, mc = toy()
    stub = stub or Stub()
    out = run_protocol(req, w, mc, {} if memories is None else memories, stub, SimSettings(seed=3), **kw)
    return out, stub


def kinds(out):
    return [t["kind"] for t in out["trials"]]


def test_appetitive_order():
    out, stub = run(ProtocolRequest("appetitive", "Treat", "plain"))
    assert kinds(out)[:12] == ["pair", "cs_minus"] * 6
    assert kinds(out)[12:] == ["test"] * 3  # CS+, CS-, air (R3 pi_vs_air)
    assert len(stub.calls) == 15
    for (keys, _, s), t in zip(stub.calls[:12], out["trials"]):
        assert s.trials == 1 and s.sim_ms == 1000.0
        assert (PAM in keys) == (t["kind"] == "pair")
        assert PPL1 not in keys
        assert t["word"] == ("treat" if t["kind"] == "pair" else "plain")
        assert t["signal"] == ("reward" if t["kind"] == "pair" else None)
    for keys, _, s in stub.calls[12:]:
        assert s.trials == 10 and PAM not in keys
    assert stub.calls[-1][0] == MBONS  # air: MBON background only
    train_seeds = [s.seed for _, _, s in stub.calls[:12]]
    assert train_seeds == [3 + i for i in range(12)]
    # independent seeds per arm (spec §15.5): CS+, CS-, air
    sa, sb, _ = arm_seeds(3, "treat", "plain")
    _, s_air, _ = arm_seeds(3, "treat", None)
    assert [s.seed for _, _, s in stub.calls[12:]] == [sa, sb, s_air]
    res = out["result"]
    for key in ("pi", "se", "n_a", "n_b", "a", "b", "choices", "interpretation", "pi_vs_air",
                "expected_pi", "expected_pi_vs_air"):
        assert key in res
    assert (res["a"], res["b"]) == ("treat", "plain")
    assert set(res["params"]) >= {"eta", "epsilon", "beta", "dan_rate_hz",
                                   "mode", "signal", "n", "m", "seed"}
    assert not {"odor_rate_hz", "mbon_background_hz"} & set(res["params"])  # spiking-only
    assert res["params"]["seed"] == 3 and res["flags"] == []
    assert out["updated"].word == "treat" and (out["updated"].factors < 1).any()


def test_aversive_uses_ppl1():
    out, stub = run(ProtocolRequest("aversive", "shock", "calm", signal="reward"))
    pairs = [c for c, t in zip(stub.calls, out["trials"]) if t["kind"] == "pair"]
    assert len(pairs) == 6
    assert all(PPL1 in keys and PAM not in keys for keys, _, _ in pairs)
    assert out["trials"][0]["signal"] == "punishment"
    assert out["trials"][0]["dan_hz"] == pytest.approx(200.0)


def test_extinction_preset():
    out, stub = run(ProtocolRequest("extinction", "shock", "calm"))
    k = kinds(out)
    assert k[:12] == ["pair", "cs_minus"] * 6
    assert k[12:18] == ["extinction"] * 6
    assert k[18:] == ["test"] * 3
    for (keys, _, _), t in zip(stub.calls[12:18], out["trials"][12:18]):
        assert PAM not in keys and PPL1 not in keys and t["word"] == "shock"
    trained, _ = run(ProtocolRequest("aversive", "shock", "calm"))
    # extinction moves factors back toward 1
    assert out["updated"].factors.mean() > trained["updated"].factors.mean()


def test_test_uses_updated_weights():
    out, stub = run(ProtocolRequest("appetitive", "treat", "plain"))
    assert stub.calls[-3][1] != stub.calls[0][1]


def test_memory_mode_starts_from_existing_and_keeps_others():
    w, mc = toy()
    other = WordMemory("other", np.full(4, 0.5))
    start = WordMemory("treat", np.full(4, 0.9))
    stub = Stub()
    out = run_protocol(ProtocolRequest("appetitive", "treat", "plain", pairings=1), w, mc,
                       {"treat": start, "other": other}, stub, SimSettings())
    # first trial ran on base * 0.9 * 0.5
    expected = effective_weights(w, [start, other], mc).matrix.data
    assert np.allclose(expected[mc.syn_pos], w.matrix.data[mc.syn_pos] * 0.45)
    assert stub.calls[0][1] == zlib.crc32(expected.tobytes())
    assert memories_unchanged(start, other)
    assert (out["updated"].factors <= 0.9).all()


def memories_unchanged(start, other):
    return np.array_equal(start.factors, np.full(4, 0.9)) and np.array_equal(other.factors, np.full(4, 0.5))


def test_failure_returns_no_update():
    memories = {"treat": WordMemory("treat", np.full(4, 0.8))}
    before = memories["treat"].factors.copy()
    with pytest.raises(RuntimeError):
        run(ProtocolRequest("appetitive", "treat", "plain"), memories, Stub(fail_on=3))
    assert list(memories) == ["treat"]
    assert np.array_equal(memories["treat"].factors, before)


def test_natural_mode_flags_weak_dopamine():
    out, stub = run(ProtocolRequest("appetitive", "treat", "plain", mode="natural"),
                    channels_cfg=channels())
    pairs = [t for t in out["trials"] if t["kind"] == "pair"]
    assert all(10 in keys and PAM not in keys
               for (keys, _, _), t in zip(stub.calls, out["trials"]) if t["kind"] == "pair")
    assert all(t["dan_hz"] == 0.0 and t["flag"] == "weak_dopamine" for t in pairs)
    assert out["result"]["flags"] == [t["i"] for t in pairs] == list(range(0, 12, 2))
    opto, _ = run(ProtocolRequest("appetitive", "treat", "plain"))
    assert all(t["flag"] is None for t in opto["trials"])


def test_natural_mode_needs_channels():
    with pytest.raises(ValueError):
        run(ProtocolRequest("appetitive", "treat", "plain", mode="natural"))


def test_same_word_rejected():
    with pytest.raises(SameWordError):
        ProtocolRequest("appetitive", "Treat ", "TREAT").validate()
    assert issubclass(SameWordError, ValueError)


def test_invalid_requests():
    for req in (ProtocolRequest("appetitive", "  ", "x"), ProtocolRequest("bogus", "a", "b"),
                ProtocolRequest("custom", "a", "b", pairings=0),
                ProtocolRequest("appetitive", "a", "b", pairings=13),
                ProtocolRequest("extinction", "a", "b", extinction=0),
                ProtocolRequest("custom", "a", "b", extinction=13),
                ProtocolRequest("custom", "a", "b", mode="laser")):
        with pytest.raises(ValueError):
            req.validate()


def test_naive_has_no_training_trials():
    out, stub = run(ProtocolRequest("naive", "a", "b"))
    assert kinds(out) == ["test"] * 3
    assert out["updated"] is None
    out, stub = run(ProtocolRequest("naive", "a", None))
    assert kinds(out) == ["test"] * 2
    assert out["result"]["b"] is None and out["result"]["pi_vs_air"] == out["result"]["pi"]
    assert out["result"]["expected_pi_vs_air"] == out["result"]["expected_pi"]


def test_custom_without_cs_minus_and_on_trial():
    seen = []
    out, _ = run(ProtocolRequest("custom", "a", None, signal="punishment", pairings=2, extinction=1),
                 on_trial=seen.append)
    assert kinds(out) == ["pair", "pair", "extinction", "test", "test"]
    assert seen == out["trials"] and [t["i"] for t in seen] == list(range(5))


def test_reproducible():
    a, _ = run(ProtocolRequest("appetitive", "treat", "plain"))
    b, _ = run(ProtocolRequest("appetitive", "treat", "plain"))
    assert a["result"] == b["result"]


def test_preference_function():
    w, mc = toy()
    stub = Stub()
    res = tpref("Treat", None, w, mc, {}, stub, SimSettings(seed=1))
    assert len(stub.calls) == 2 and stub.calls[1][0] == MBONS
    assert all(i[6] == BG_HZ and i[7] == BG_HZ for i in stub.inputs)
    assert -1.0 <= res["expected_pi"] <= 1.0
    assert (res["a"], res["b"]) == ("treat", None)
    assert res["n_a"] + res["n_b"] == 10


def test_validate_ignores_unused_counts():
    ProtocolRequest("naive", "a", "b", pairings=0, extinction=99).validate()
    ProtocolRequest("appetitive", "a", "b", extinction=99).validate()
    ProtocolRequest("custom", "a", "b", extinction=0).validate()


def test_natural_naive_needs_no_channels():
    out, _ = run(ProtocolRequest("naive", "a", "b", mode="natural"))
    assert out["result"]["flags"] == []


@pytest.mark.parametrize("preset", ["appetitive", "extinction", "naive"])
def test_pis_match_test_preference(preset):
    w, mc = toy()
    memories = {"other": WordMemory("other", np.full(4, 0.7))}
    settings = SimSettings(seed=11)
    out = run_protocol(ProtocolRequest(preset, "Treat", "plain"), w, mc, memories, Stub(), settings)
    after = dict(memories)
    if out["updated"] is not None:
        after["treat"] = out["updated"]
    res = out["result"]
    vs_air = tpref("treat", None, w, mc, after, Stub(), settings)
    vs_minus = tpref("treat", "plain", w, mc, after, Stub(), settings)
    assert res["pi_vs_air"] == vs_air["pi"]
    assert (res["pi"], res["choices"]) == (vs_minus["pi"], vs_minus["choices"])
    assert res["expected_pi_vs_air"] == vs_air["expected_pi"]
    assert res["expected_pi"] == vs_minus["expected_pi"]


def test_arm_seeds_independent():
    sa, sb, sc = arm_seeds(0, "treat", "apple")
    assert len({sa, sb, sc}) == 3
    assert arm_seeds(0, "treat", "apple") == (sa, sb, sc)  # deterministic
    assert arm_seeds(0, "treat", None)[0] == sa  # the A arm depends only on (seed, A)
    assert arm_seeds(0, "apple", "pear")[2] != sc  # choice draws differ between tests
    assert arm_seeds(1, "treat", "apple") != (sa, sb, sc)
    assert all(isinstance(x, int) and 0 <= x < 2**32 for x in (sa, sb, sc))


def test_sampled_pi_unbiased_across_pairs():
    """Equal drives: choices with per-test seeds average to ~0 over many word pairs
    (with one shared choice seed every pair would repeat the same draws)."""
    from flybrain import tmaze
    d = np.zeros(100)
    pis = [tmaze.preference(d, d, 1.0, arm_seeds(0, f"w{i}", f"v{i}")[2])["pi"] for i in range(200)]
    assert abs(np.mean(pis)) < 0.02 and len(set(pis)) > 5


def test_interpretation_uses_se():
    # n = 10: PI 0.2 -> se 0.31 (no clear preference); PI 0.6 -> se 0.25 (clear)
    assert "no clear preference" in _interpretation("treat", None, 0.2, 0.31)
    assert "no clear preference" in _interpretation("treat", "x", -0.2, 0.31)
    assert _interpretation("treat", None, 0.6, 0.25) == "Flies approached 'treat' over air (PI +0.60)"
    assert _interpretation("treat", "x", -0.6, 0.25) == "Flies avoided 'treat' over 'x' (PI -0.60)"
    assert "approached" in _interpretation("treat", None, 1.0, 0.0)


@pytest.mark.parametrize("preset", ["appetitive", "extinction", "naive"])
def test_mbon_background_on_every_call(preset):
    """Every simulate call (pairing, CS-, extinction, test arms, air) gets the MBON
    background, summed with any other input on the same row."""
    w, mc = toy()
    mc.pn_rows = {g: np.array([i, 6]) for i, g in enumerate(mc.glomeruli)}  # odor also hits MBON 6
    stub = Stub()
    out = run_protocol(ProtocolRequest(preset, "treat", "plain"), w, mc, {}, stub, SimSettings())
    assert len(stub.inputs) == len(out["trials"]) > 0
    for inp, t in zip(stub.inputs, out["trials"]):
        assert inp[7] == BG_HZ
        odor = t["word"] is not None
        assert inp[6] == BG_HZ + (mc.params["odor_rate_hz"] if odor else 0.0)
    air = [i for i, t in zip(stub.inputs, out["trials"]) if t["word"] is None]
    assert air == [{6: BG_HZ, 7: BG_HZ}]
