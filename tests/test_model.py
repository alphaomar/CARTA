import numpy as np
import torch
from carta import CARTA, make_synthetic, fit, Config


def test_heads_shapes_and_ranges():
    data = make_synthetic(n_regions=3, districts_per_region=2, wards_per_district=10, seed=1)
    A = data.mean_adjacency(); net = CARTA(data.X.shape[1]); net.eval()
    pi, mu, lam, logit = net.heads(torch.tensor(data.X), A, offset=0.0)
    assert pi.shape == (data.n,) and ((pi > 0) & (pi < 1)).all() and (mu > 0).all()
    assert torch.allclose(lam, pi * mu)


def test_mean_adjacency_rows_sum_to_one():
    data = make_synthetic(n_regions=2, districts_per_region=2, wards_per_district=9, seed=2)
    rows = torch.sparse.sum(data.mean_adjacency(), 1).to_dense().numpy()
    deg = np.bincount(np.concatenate([data.edges[0], data.edges[1]]), minlength=data.n)
    assert np.allclose(rows[deg > 0], 1.0)


def test_fit_is_deterministic():
    data = make_synthetic(n_regions=4, districts_per_region=3, wards_per_district=10, seed=3)
    tr = np.ones(data.n_districts, bool); cfg = Config(setting='S2', max_epochs=60)
    a, b = fit(data, tr, 7, cfg), fit(data, tr, 7, cfg)
    for x, y in zip(a, b): assert np.allclose(x, y)
