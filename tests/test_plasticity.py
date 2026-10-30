import numpy as np
import pytest
from scipy.sparse import csr_matrix

from flybrain.memory_config import MemoryConfig
from flybrain.models import Weights
from flybrain.plasticity import compartment_dopamine, extinguish, kc_active, learn

# rows: 0,1 = KC; 2,3 = MBON; 4 = DAN (-> MBON 2 only)
# synapses (CSR order): KC0->MBON2, KC1->MBON2, KC1->MBON3


def toy():
    dense = np.zeros((5, 5), dtype=np.float32)
    dense[0, 2] = 3
    dense[1, 2] = 2
    dense[1, 3] = 4
    dense[4, 2] = 5
    dense[0, 4] = -1  # not KC->MBON
    m = csr_matrix(dense)
    m.sort_indices()
    ids = np.arange(100, 105, dtype=np.int64)
    w = Weights(m, ids, ["KC", "KC", "MBON", "MBON", "PAM"], {int(r): i for i, r in enumerate(ids)})
    syn_pre = np.array([0, 1, 1])
    syn_post = np.array([2, 2, 3])
    pos = []
    for a, b in zip(syn_pre, syn_post):
        lo, hi = m.indptr[a], m.indptr[a + 1]
        pos.append(lo + int(np.where(m.indices[lo:hi] == b)[0][0]))
    mc = MemoryConfig(
        glomeruli=[], orn_rows={}, kc_rows=np.array([0, 1]), mbon_rows=np.array([2, 3]),
        pam_rows=np.array([4]), ppl1_rows=np.array([], dtype=np.int64),
        mbon_sign=np.array([1, -1], dtype=np.int8),
        syn_pos=np.array(pos), syn_pre=syn_pre, syn_post=syn_post,
        syn_key=np.stack([ids[syn_pre], ids[syn_post]], axis=1),
        mbon_dans={2: (np.array([4]), np.array([5.0], dtype=np.float32))},
        params={"eta": 0.2, "epsilon": 0.3, "floor": 0.05, "kc_threshold_hz": 10.0, "dan_ref_hz": 100.0},
        natural={},
    )
    return w, mc


def rates(kc0=0.0, kc1=0.0, dan=0.0):
    r = np.zeros(5)
    r[0], r[1], r[4] = kc0, kc1, dan
    return r


def test_kc_active_and_dopamine():
    _, mc = toy()
    assert kc_active(rates(kc0=10.0, kc1=9.9), mc).tolist() == [True, False, False]
    d = compartment_dopamine(rates(dan=50.0), mc)
    assert d.tolist() == pytest.approx([0.5, 0.5, 0.0])
    assert compartment_dopamine(rates(dan=500.0), mc).max() == 1.0


def test_learn_only_coincident():
    _, mc = toy()
    f = np.ones(3)
    out = learn(f, rates(kc0=20, kc1=20, dan=100), mc)
    assert out[:2] == pytest.approx([0.8, 0.8])
    assert out[2] == 1.0  # MBON 3 has no DAN
    assert (f == 1).all()  # input not mutated
    assert (learn(f, rates(kc0=0, kc1=0, dan=100), mc) == 1).all()  # KC inactive
    assert (learn(f, rates(kc0=20, kc1=20, dan=0), mc) == 1).all()  # dopamine 0
    only0 = learn(f, rates(kc0=20, kc1=0, dan=100), mc)
    assert only0.tolist() == pytest.approx([0.8, 1.0, 1.0])


def test_learn_floor():
    _, mc = toy()
    f = np.ones(3)
    for _ in range(20):
        f = learn(f, rates(20, 20, 100), mc)
    assert f[:2].min() >= 0.05


def test_extinguish_toward_one_never_past():
    _, mc = toy()
    f = np.array([0.2, 0.2, 0.2])
    prev = f
    for _ in range(30):
        f = extinguish(f, rates(kc0=20, kc1=20), mc)
        assert (f >= prev).all() and (f <= 1).all()
        prev = f
    assert f.max() <= 1.0
    f0 = np.array([0.2, 0.2, 0.2])
    assert (extinguish(f0, rates(0, 0), mc) == f0).all()
    one = extinguish(f0, rates(kc0=20), mc)
    assert one[0] == pytest.approx(0.2 + 0.3 * 0.8) and one[1] == 0.2
