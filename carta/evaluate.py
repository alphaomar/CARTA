"""Metrics and region-block bootstrap used in the paper.

coverage AUC      AUC of the coverage score (pi) for 'the census enumerated the ward', pooled and within districts
MAE               mean absolute error of allocated counts against the census-enumerated count
gap AUC           among wards the census did not enumerate, AUC of lambda for 'administrative records exist'
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score
from .data import WardData

METRICS = ('coverage_auc', 'coverage_auc_within', 'mae', 'gap_auc')


def scores(data: WardData, coverage: np.ndarray, alloc: np.ndarray, gap: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """Headline metrics on wards `idx` (default: the scoring wards)."""
    idx = data.scoring_wards() if idx is None else idx
    e = data.enumerated.astype(int); y = data.y
    wd = []
    for d in np.unique(data.district[idx]):
        i = idx[data.district[idx] == d]
        if 0 < e[i].sum() < len(i): wd.append(roc_auc_score(e[i], coverage[i]))
    ne = idx[e[idx] == 0]; t = (data.admin[ne] > 0).astype(int)
    return dict(coverage_auc=roc_auc_score(e[idx], coverage[idx]), coverage_auc_within=float(np.mean(wd)),
                mae=float(np.mean(np.abs(alloc[idx] - y[idx]))),
                gap_auc=roc_auc_score(t, gap[ne]) if 0 < t.sum() < len(t) else float('nan'))


def paired_bootstrap(data: WardData, a: dict, b: dict, draws: int = 1000, seed: int = 2026) -> dict:
    """95% interval of (metric of a) - (metric of b), resampling whole regions. a and b are dicts with keys
    'coverage', 'alloc', 'gap'."""
    ev = data.scoring_wards(); rng = np.random.default_rng(seed); regions = np.unique(data.region[ev])
    diffs = []
    for _ in range(draws):
        idx = np.concatenate([ev[data.region[ev] == r] for r in rng.choice(regions, len(regions))])
        sa, sb = scores(data, idx=idx, **a), scores(data, idx=idx, **b)
        diffs.append([sa[m] - sb[m] for m in METRICS])
    diffs = np.array(diffs); pa, pb = scores(data, **a), scores(data, **b)
    return {m: (pa[m] - pb[m], np.nanpercentile(diffs[:, j], 2.5), np.nanpercentile(diffs[:, j], 97.5)) for j, m in enumerate(METRICS)}


def rule_prediction(data: WardData) -> dict:
    """The satellite allocation rule sqrt(lights x buildings), in the format of `scores`."""
    from .allocate import allocate
    return dict(coverage=data.rule, alloc=allocate(data.rule, data.district, data.totals()), gap=data.rule)


def as_prediction(cv_out: dict) -> dict:
    """Convert `train.cross_validate` output to the format of `scores`."""
    # two-part models rank coverage by pi; the one-part model by its allocated count (as in Table 3 of the paper)
    cov = cv_out['pi'] if not np.isnan(cv_out['pi']).all() else cv_out['alloc']
    return dict(coverage=cov, alloc=cv_out['alloc'], gap=cv_out['lam'])
