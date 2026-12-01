"""R3.7 / R3.3: split-conformal 90% intervals for allocated census counts of the rule, CARTA-1P, CARTA-S1 and CARTA-S2.
Calibration = a random 10% of scoring districts (at least 1), test = the other scoring wards; 500 draws (seed 2026).
Score r = |y - yhat| / sqrt(yhat + 1).  Variants:
  split      q = ceil((n+1)(1-a))-th smallest score over the n calibration wards (Lei et al. 2018)
  mondrian   the same within terciles of yhat (cut points from the calibration wards)
  district   'subsample once' (Dunn, Wasserman and Ramdas 2023): one random ward per calibration district, q from those
             m scores (ceil((m+1)(1-a))-th smallest; infinite if that exceeds m) -> marginal coverage for a ward of a new district
Reported: ward-level coverage, district-weighted coverage (each test district weight 1), their 5th/95th percentiles over
draws, mean width, coverage in the top tercile of yhat. Writes revision3/outputs/r3_conformal.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT+'/revision3/analysis'); import r3lib as R
from r3_eval_helpers import load_models
from lib_ds import DIST
O = ROOT+'/revision3/outputs'; A = 0.1
M, D = load_models(); ev, _ = R.masks(0.95); ev = np.where(ev)[0]; y = D.yc.values
dists = np.unique(DIST[ev]); rng = np.random.default_rng(2026); rows = []
def q_of(s, n): k = int(np.ceil((n + 1) * (1 - A))); return np.inf if k > n else np.sort(s)[k - 1]
draws = []
for _ in range(500):
    cal_d = rng.choice(dists, max(1, int(round(0.1 * len(dists)))), replace=False)
    pick = {d: rng.integers(10 ** 9) for d in cal_d}; draws.append((cal_d, pick))
for name, yh in M.items():
    sc = np.abs(y - yh) / np.sqrt(yh + 1); res = {v: [] for v in ('split', 'mondrian', 'district')}
    for cal_d, pick in draws:
        cal = ev[np.isin(DIST[ev], cal_d)]; te = ev[~np.isin(DIST[ev], cal_d)]
        cuts = np.quantile(yh[cal], [1 / 3, 2 / 3]); tc = np.digitize(yh, cuts)
        one = np.array([np.random.default_rng(pick[d]).choice(cal[DIST[cal] == d]) for d in cal_d])
        qs = {'split': np.full(len(y), q_of(sc[cal], len(cal))), 'district': np.full(len(y), q_of(sc[one], len(one)))}
        qm = np.zeros(len(y))
        for g in range(3): qm[tc == g] = q_of(sc[cal][tc[cal] == g], int((tc[cal] == g).sum()))
        qs['mondrian'] = qm
        for v, q in qs.items():
            lo = np.maximum(0, yh - q * np.sqrt(yh + 1)); hi = yh + q * np.sqrt(yh + 1); cov = (y >= lo) & (y <= hi)
            dw = pd.Series(cov[te]).groupby(DIST[te]).mean().mean()
            top = te[tc[te] == 2]
            res[v].append((cov[te].mean(), dw, np.mean(np.minimum(hi[te], 1e6) - lo[te]), np.isinf(q[te]).mean(), cov[top].mean()))
    for v, r in res.items():
        r = np.array(r)
        rows.append(dict(model=name, variant=v, cover=r[:, 0].mean(), cover_p5=np.percentile(r[:, 0], 5), cover_p95=np.percentile(r[:, 0], 95),
                         cover_district=r[:, 1].mean(), cover_district_p5=np.percentile(r[:, 1], 5), cover_district_p95=np.percentile(r[:, 1], 95),
                         width=r[:, 2].mean(), share_infinite=r[:, 3].mean(), cover_top_tercile=r[:, 4].mean(), n_cal_districts=len(draws[0][0])))
T = pd.DataFrame(rows); T.to_csv(f'{O}/r3_conformal.csv', index=False); print(T.round(3).to_string())
