"""Round-3 evaluation. Same metrics as revision/analysis/eval_v3.py (coverage AUC pooled and within district, census
MAE overall / fully / partly enumerated, gap AUC of lambda among unenumerated wards) and the same region-block
bootstrap (1,000 draws, seed 2026). Adds virtual K_d-truncated models (R3.2) and paired comparisons with any model.
usage: python3 r3_eval.py <task>   tasks: main | knoise | robust | partition | linkage
Writes revision3/outputs/r3_eval_<task>.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ROOT+'/revision3/analysis'); import r3lib as R
from lib_ds import DIST, REG, ND
O = ROOT+'/revision3/outputs'; RO = ROOT+'/revision/outputs'
COLS = ['cov_AUC', 'cov_AUC_within', 'MAE', 'MAE_full', 'MAE_part', 'gap_AUC']

def ens(D, m, k, seeds=None):
    cs = [c for c in D.columns if re.fullmatch(re.escape(m) + r'_s(\d+)_' + k, c) and (seeds is None or int(re.fullmatch(re.escape(m) + r'_s(\d+)_' + k, c).group(1)) in seeds)]
    return D[cs].mean(1).values

def model(D, m, seeds=None):
    two = not (m.startswith('onepart') or m.endswith('_1P'))
    lam = ens(D, m, 'lam', seeds); mu = ens(D, m, 'mu', seeds)
    if two: pi = ens(D, m, 'pi', seeds); return dict(lam=lam, cov=pi, gap=pi * mu, pi=pi, raw=pi * mu)
    return dict(lam=lam, cov=lam, gap=mu, pi=None, raw=mu)   # one part: coverage score = allocated count, as in Table 3 (eval_v3.py)

def rule(D): return dict(lam=D.rule_alloc.values, cov=D.rule.values, gap=D.rule.values, raw=D.rule.values, pi=None)

def truncate(s, enum, T, sel_key='cov', w_key='raw'):
    """Keep, in each district, the K_d wards with the highest selection score; allocate T_d in proportion to w among them."""
    Kd = np.bincount(DIST, weights=enum, minlength=ND).astype(int); lam = np.zeros(len(enum))
    for d in range(ND):
        i = np.where(DIST == d)[0]
        if Kd[d] == 0 or T[d] == 0: continue
        keep = i[np.argsort(-s[sel_key][i])[:Kd[d]]]; w = np.clip(s[w_key][keep], 1e-12, None); lam[keep] = T[d] * w / w.sum()
    return dict(s, lam=lam)

class Scorer:
    def __init__(s, D, ev):
        s.yc = D.yc.values; s.en = D.enum.values.astype(int); s.ad = D.admin.values; s.ev = ev
        s.pos = pd.Series(s.en).groupby(DIST).transform('mean').values
        rng = np.random.default_rng(2026); Rg = np.unique(REG[ev])
        s.boots = [np.concatenate([ev[REG[ev] == r] for r in rng.choice(Rg, len(Rg))]) for _ in range(1000)]
    def wd(s, sc, idx):
        v = [roc_auc_score(s.en[i], sc[i]) for d in np.unique(DIST[idx]) for i in [idx[DIST[idx] == d]] if 0 < s.en[i].sum() < len(i)]
        return np.mean(v)
    def stats(s, m, idx):
        full = idx[s.pos[idx] >= 0.9]; part = idx[s.pos[idx] < 0.9]; ne = idx[s.en[idx] == 0]
        return np.array([roc_auc_score(s.en[idx], m['cov'][idx]), s.wd(m['cov'], idx), np.mean(abs(m['lam'][idx] - s.yc[idx])),
                         np.mean(abs(m['lam'][full] - s.yc[full])), np.mean(abs(m['lam'][part] - s.yc[part])),
                         roc_auc_score((s.ad[ne] > 0).astype(int), m['gap'][ne])])
    def table(s, M, refs=('rule',), boot=True):
        rows = []; bb = {r: np.array([s.stats(M[r], i) for i in s.boots]) for r in refs if boot}
        pt = {r: s.stats(M[r], s.ev) for r in refs}
        for name, m in M.items():
            p = s.stats(m, s.ev); row = dict(model=name, **dict(zip(COLS, p)))
            if boot:
                dd = np.array([s.stats(m, i) for i in s.boots])
                for r in refs:
                    if r == name: continue
                    d = dd - bb[r]
                    for j, c in enumerate(COLS):
                        row[f'd_{c}_vs_{r}'] = p[j] - pt[r][j]; row[f'lo_{c}_vs_{r}'] = np.percentile(d[:, j], 2.5); row[f'hi_{c}_vs_{r}'] = np.percentile(d[:, j], 97.5)
            rows.append(row)
        return pd.DataFrame(rows)

def seedmean(S, D, m, seeds):
    return np.mean([S.stats(model(D, m, [k]), S.ev) for k in seeds], 0)

task = sys.argv[1]
if task == 'main':
    B = pd.read_csv(f'{O}/r3_baseline_preds.csv', index_col=0); Ln = pd.read_csv(f'{O}/r3_linear_preds.csv', index_col=0)
    Sp = pd.read_csv(f'{O}/r3_supervised_preds.csv', index_col=0); Bb = pd.read_csv(f'{RO}/tv_backbones_preds.csv', index_col=0)
    ev, _ = R.masks(0.95); ev = np.where(ev)[0]; S = Scorer(B, ev); T = np.bincount(DIST, weights=B.yc.values, minlength=ND)
    M = {'rule': rule(B), 'carta_S2': model(B, 'carta_S2'), 'carta_S1': model(B, 'carta_S1'), 'carta_1P': model(Bb, 'onepart_sage'),
         'linlag_S2': model(Ln, 'linlag_S2'), 'linlag_S1': model(Ln, 'linlag_S1'), 'carta_sup': model(Sp, 'carta_sup')}
    M['rule_K'] = truncate(M['rule'], B.enum.values, T); M['carta_S2_K'] = truncate(M['carta_S2'], B.enum.values, T)
    M['linlag_S2_K'] = truncate(M['linlag_S2'], B.enum.values, T)
    sup = pd.read_csv(f'{RO}/r1_6_supervised_preds.csv', index_col=0).supervised_p.values
    M['lgbm_sup_cov'] = dict(cov=sup, gap=sup, lam=M['rule']['lam'], raw=sup, pi=sup)   # coverage/gap only; lam placeholder = rule
    out = S.table(M, refs=('rule', 'carta_S2'))
elif task == 'knoise':
    B = pd.read_csv(f'{O}/r3_baseline_preds.csv', index_col=0); Kn = pd.read_csv(f'{O}/r3_knoise_preds.csv', index_col=0)
    ev, _ = R.masks(0.95); ev = np.where(ev)[0]; S = Scorer(B, ev)
    M = {'rule': rule(B), 'carta_S2': model(B, 'carta_S2'), 'carta_S1': model(B, 'carta_S1')}
    for m in ('carta_S2_knoise0.1', 'carta_S2_knoise0.3', 'carta_S2_kscale0.8'): M[m] = model(Kn, m)
    out = S.table(M, refs=('rule', 'carta_S2'))
elif task == 'robust':
    Rb = pd.read_csv(f'{O}/r3_robust_preds.csv', index_col=0); B = pd.read_csv(f'{O}/r3_baseline_preds.csv', index_col=0)
    ev, _ = R.masks(0.95); ev = np.where(ev)[0]; S = Scorer(Rb, ev)
    names = sorted({re.sub(r'_s\d+_lam$', '', c) for c in Rb.columns if c.endswith('_lam')})
    rows = [dict(model='rule', **dict(zip(COLS, S.stats(rule(Rb), ev))))]
    for m in ('carta_S2', 'carta_S1'): rows.append(dict(model=m + '_all', **dict(zip(COLS, seedmean(S, B, m, [0, 1, 2])))))
    for m in names: rows.append(dict(model=m, **dict(zip(COLS, seedmean(S, Rb, m, [0, 1, 2])))))
    out = pd.DataFrame(rows)
elif task == 'partition':
    rows = []
    for k in (1, 2):
        D = pd.read_csv(f'{O}/r3_partition_p{k}_preds.csv', index_col=0); ev, _ = R.masks(0.95); ev = np.where(ev)[0]; S = Scorer(D, ev)
        M = {'rule': rule(D), 'carta_S2': model(D, 'carta_S2'), 'carta_S1': model(D, 'carta_S1'), 'carta_1P': model(D, 'carta_1P'), 'linlag_S2': model(D, 'linlag_S2')}
        t = S.table(M, refs=('rule', 'carta_S2')); t.insert(0, 'partition', k); rows.append(t)
    out = pd.concat(rows)
elif task == 'linkage':
    rows = []
    for thr in (0.90, 0.80):
        D = pd.read_csv(f'{O}/r3_linkage_thr{thr:.2f}_preds.csv', index_col=0); ev, ok = R.masks(thr); ev = np.where(ev)[0]; S = Scorer(D, ev)
        M = {'rule': rule(D), 'carta_S2': model(D, 'carta_S2'), 'carta_S1': model(D, 'carta_S1')}
        t = S.table(M, refs=('rule',)); t.insert(0, 'thr', thr); t.insert(1, 'n_wards', len(ev)); t.insert(2, 'n_districts', int(ok.sum())); rows.append(t)
    out = pd.concat(rows)
out.to_csv(f'{O}/r3_eval_{task}.csv', index=False)
pd.set_option('display.width', 250, 'display.max_columns', 30)
print(out[[c for c in out.columns if not c.startswith(('lo_', 'hi_'))]].round(3).to_string())
