import numpy as np
from carta import allocate, allocate_truncated


def test_allocation_preserves_totals():
    rng = np.random.default_rng(0); d = rng.integers(0, 7, 200); T = rng.integers(0, 500, 7).astype(float)
    a = allocate(rng.gamma(1.0, 2.0, 200), d, T)
    assert np.allclose(np.bincount(d, weights=a, minlength=7), T)
    assert (a >= 0).all()


def test_allocation_is_scale_invariant_within_districts():
    rng = np.random.default_rng(1); d = rng.integers(0, 5, 100); T = np.full(5, 100.0); lam = rng.gamma(1.0, 1.0, 100)
    c = rng.uniform(0.1, 10, 5)[d]   # a different constant per district
    assert np.allclose(allocate(lam, d, T), allocate(lam * c, d, T))


def test_truncated_allocation_uses_k_wards():
    d = np.repeat(np.arange(3), 10); T = np.array([30.0, 0.0, 12.0]); k = np.array([3, 5, 2])
    s = np.tile(np.arange(10.0), 3); a = allocate_truncated(s, np.ones(30), d, T, k)
    assert np.allclose(np.bincount(d, weights=a), T)
    assert ((a > 0).reshape(3, 10).sum(1) == [3, 0, 2]).all()
