import numpy as np
from carta import make_synthetic, Config, cross_validate, scores, as_prediction, rule_prediction, intervals


def test_s2_learns_coverage_from_aggregates():
    """On the simulated register (coverage driven by the neighbourhood), CARTA-S2 trained on district totals and
    coverage counts only must rank enumerated wards better than chance and than the satellite rule."""
    data = make_synthetic(n_regions=8, districts_per_region=5, wards_per_district=16, seed=0)
    out = cross_validate(data, Config(setting='S2', max_epochs=600), seeds=(0,))
    s, r = scores(data, **as_prediction(out)), scores(data, **rule_prediction(data))
    assert s['coverage_auc'] > 0.7
    assert s['coverage_auc'] > r['coverage_auc']
    assert np.allclose(np.bincount(data.district, weights=out['alloc'])[data.reliable], data.totals()[data.reliable])


def test_conformal_split_reaches_nominal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0); y_hat = rng.gamma(2, 5, 4000); y = rng.poisson(y_hat).astype(float)
    cal = np.arange(2000); te = np.arange(2000, 4000)
    for m in ('split', 'mondrian'):
        lo, hi = intervals(y_hat, y, cal, alpha=0.1, method=m)
        assert 0.87 < np.mean((y[te] >= lo[te]) & (y[te] <= hi[te])) < 0.93
