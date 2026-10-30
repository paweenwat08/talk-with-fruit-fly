import random
import string

import numpy as np
import pytest

from flybrain.memory_config import MemoryConfig
from flybrain.odor import normalize_word, odor_code, odor_inputs

ALL = [f"G{i:02d}" for i in range(40)] + ["V", "DA1"]
EXCLUDED = ["V", "DA1"]
# pool filtered exactly as load_memory_config does: sorted, exclusions removed
POOL = sorted(g for g in ALL if g not in set(EXCLUDED))


def toy_mcfg(rate=80.0):
    e = np.array([], dtype=np.int64)
    rows = {g: np.array([2 * i, 2 * i + 1], dtype=np.int64) for i, g in enumerate(POOL)}
    return MemoryConfig(
        glomeruli=list(POOL), orn_rows=rows, kc_rows=e, mbon_rows=e, pam_rows=e, ppl1_rows=e,
        mbon_sign=np.array([], dtype=np.int8), syn_pos=e, syn_pre=e, syn_post=e,
        syn_key=np.zeros((0, 2), dtype=np.int64), mbon_dans={},
        params={"odor_rate_hz": rate}, natural={},
    )


def test_normalize():
    assert normalize_word(" Treat! ") == normalize_word("TREAT") == normalize_word("treat") == "treat"
    assert normalize_word("นี่น้ำตาล") == "นี่น้ำตาล"
    assert normalize_word("น้ำ") == "น้ำ" and normalize_word("นี่") == "นี่"
    assert normalize_word("«น้ำ»") == "น้ำ"
    for bad in ("!!!", "", "a" * 31):
        with pytest.raises(ValueError, match="invalid word"):
            normalize_word(bad)
    assert normalize_word("a" * 30) == "a" * 30


@pytest.mark.parametrize("x", ["İ", " Treat! ", "น้ำ", "«น้ำ»", "É"])
def test_normalize_idempotent(x):
    assert normalize_word(normalize_word(x)) == normalize_word(x)


def test_code_golden():
    assert odor_code("treat", POOL) == ["G02", "G13", "G31"]


def test_code_deterministic():
    a, b = odor_code("treat", POOL), odor_code("treat", POOL)
    assert a == b
    assert len(set(a)) == 3 and set(a) <= set(POOL)
    assert a == sorted(a)


def test_code_independent_of_case():
    assert odor_code(normalize_word("Treat "), POOL) == odor_code(normalize_word("treat"), POOL)


def test_code_never_excluded():
    assert not set(EXCLUDED) & set(POOL) and len(POOL) == 40
    rng = random.Random(0)
    for _ in range(200):
        w = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(1, 12)))
        assert not set(odor_code(w, POOL)) & set(EXCLUDED)


def test_inputs_cover_orns():
    m = toy_mcfg()
    code = odor_code("treat", m.glomeruli)
    expected = {int(r) for g in code for r in m.orn_rows[g]}
    got = odor_inputs(" Treat! ", m)
    assert set(got) == expected and set(got.values()) == {80.0}
    assert set(odor_inputs("treat", m, rate_hz=5.0).values()) == {5.0}
