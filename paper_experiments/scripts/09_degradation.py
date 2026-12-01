"""Degradation tests. (a) Noisy training totals: each training district's totals multiplied by exp(N(0, sigma)),
sigma in {0.1, 0.3, 0.5}; test allocation uses the published (true) totals. (b) Satellite feature-group removal:
models retrained without one group; the rule falls back to the remaining layer. 3 seeds; same folds.
usage: python3 09_degradation.py <n_seeds>"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import *
NS=int(sys.argv[1]); FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
CFG={'agg_poisson_linear':dict(kind='linear',lr=0.03),'agg_gnn':dict(kind='gnn'),'agg_gnn_hier_multitask':dict(kind='gnn_hier',multitask=True)}
def cv(m,s,**kw):
    p=np.zeros(N)
    for tr,te in FOLDS:
        d=np.zeros(ND,bool); d[tr]=True; lam=fit_agg(d,7000+s,**CFG[m],**kw); tew=np.isin(DIST,te); p[tew]=allocate(lam,tew)[tew]
    return p
rows=[]
for sig in (0.1,0.3,0.5):
    for m in CFG:
        for s in range(NS):
            r=dict(test='noisy_totals',level=sig,model=m,seed=s,**metrics(cv(m,s,tot_noise=sig))); rows.append(r); print(r,flush=True)
GROUPS={'no_lights':['viirs','litpix'],'no_buildings':['bld'],'no_ghsl_wsf':['ghsl','wsf']}
FALLBACK={'no_lights':W.bld_t50_23.values,'no_buildings':W.viirs23.clip(lower=0).values,'no_ghsl_wsf':RULE}
for gname,pref in GROUPS.items():
    rows.append(dict(test='drop_features',level=gname,model='rule_fallback',seed=0,**metrics(allocate(FALLBACK[gname],np.ones(N,bool)))))
    for m in CFG:
        for s in range(NS):
            r=dict(test='drop_features',level=gname,model=m,seed=s,**metrics(cv(m,s,drop_feats=pref))); rows.append(r); print(r,flush=True)
R=pd.DataFrame(rows); R.to_csv(f'{O}/09_degradation.csv',index=False)
print(R.groupby(['test','level','model']).mean(numeric_only=True).drop(columns='seed')[['MAE','spearman','within_district_spearman','top10_recall']].round(3).to_string())
