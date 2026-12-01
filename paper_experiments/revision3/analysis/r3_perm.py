"""R3.4: region-level sign-flip permutation tests with Holm adjustment for the headline family.
For each scoring region r, d_r = metric(model, wards of r) - metric(rule, wards of r) (coverage AUC, census MAE, gap AUC;
regions where a metric is undefined are dropped for that metric). Statistic = mean of d_r. Under H0 the d_r are symmetric
about 0; 10,000 random sign flips (seed 2026), two-sided p. Holm over the 6 contrasts (CARTA-S2 and CARTA-S1 x 3 tasks).
Writes revision3/outputs/r3_perm.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ROOT+'/revision3/analysis'); import r3lib as R
from r3_eval_helpers import _ens
from lib_ds import REG
O = ROOT+'/revision3/outputs'
B = pd.read_csv(f'{O}/r3_baseline_preds.csv', index_col=0); ev, _ = R.masks(0.95); ev = np.where(ev)[0]
y = B.yc.values; en = B.enum.values.astype(int); ad = B.admin.values
def mdl(m): pi = _ens(B, m, 'pi'); return dict(cov=pi, lam=_ens(B, m, 'lam'), gap=pi * _ens(B, m, 'mu'))
M = {'rule': dict(cov=B.rule.values, lam=B.rule_alloc.values, gap=B.rule.values), 'carta_S2': mdl('carta_S2'), 'carta_S1': mdl('carta_S1')}
def met(s, i, k):
    if k == 'cov': return roc_auc_score(en[i], s['cov'][i]) if 0 < en[i].sum() < len(i) else np.nan
    if k == 'MAE': return np.mean(abs(s['lam'][i] - y[i]))
    ne = i[en[i] == 0]; t = (ad[ne] > 0).astype(int)
    return roc_auc_score(t, s['gap'][ne]) if 0 < t.sum() < len(t) else np.nan
rng = np.random.default_rng(2026); rows = []
for m in ('carta_S2', 'carta_S1'):
    for k in ('cov', 'MAE', 'gap'):
        d = np.array([met(M[m], ev[REG[ev] == r], k) - met(M['rule'], ev[REG[ev] == r], k) for r in np.unique(REG[ev])]); d = d[~np.isnan(d)]
        obs = d.mean(); flips = rng.choice([-1, 1], (10000, len(d))); null = (flips * d).mean(1)
        p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)
        rows.append(dict(model=m, metric=k, n_regions=len(d), mean_region_diff=obs, regions_favourable=int(np.sum(d > 0) if k != 'MAE' else np.sum(d < 0)), p_perm=p))
T = pd.DataFrame(rows).sort_values('p_perm').reset_index(drop=True); n = len(T)
T['p_holm'] = np.maximum.accumulate([min(1, (n - i) * p) for i, p in enumerate(T.p_perm)])
T.to_csv(f'{O}/r3_perm.csv', index=False); print(T.round(4).to_string())
