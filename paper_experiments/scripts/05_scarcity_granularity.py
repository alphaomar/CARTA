"""Supervision granularity (district vs region totals) and label scarcity (share of training districts with totals).
Same fold partition as round 1/2. usage: python3 05_scarcity_granularity.py <n_seeds> <model list>"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import *
NS=int(sys.argv[1]); models=sys.argv[2].split(',')
FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
CFG={'agg_poisson_linear':dict(kind='linear',lr=0.03),'agg_gnn_hier':dict(kind='gnn_hier'),
     'agg_gnn_hier_offset':dict(kind='gnn_hier',offset_rule=True),'agg_gnn_hier_multitask':dict(kind='gnn_hier',multitask=True),
     'agg_gnn_hier_offset_multitask':dict(kind='gnn_hier',offset_rule=True,multitask=True)}
rows=[]
# region-level supervision: train on region totals, allocate region totals of test regions
p=allocate(RULE,np.ones(N,bool),g=REG,ng=NR); rows.append(dict(setting='region_totals',frac=1.0,model='rule',seed=0,**metrics(p)))
for m in models:
    for s in range(NS):
        p=np.zeros(N)
        for tr,te in FOLDS:
            regs_tr=np.unique(DREG[tr]); gtr=np.zeros(NR,bool); gtr[regs_tr]=True
            lam=fit_agg(gtr,3000+s,g=REG,ng=NR,val_frac=0.25,**CFG[m]); tew=np.isin(DIST,te)
            p[tew]=allocate(lam,tew,g=REG,ng=NR)[tew]
        r=dict(setting='region_totals',frac=1.0,model=m,seed=s,**metrics(p)); rows.append(r); print(r,flush=True)
# district supervision with fewer training districts
for frac in (0.25,0.5):
    for m in models:
        for s in range(NS):
            rng=np.random.default_rng(4000+s); p=np.zeros(N)
            for tr,te in FOLDS:
                keep=rng.choice(tr,max(4,int(frac*len(tr))),replace=False); d=np.zeros(ND,bool); d[keep]=True
                lam=fit_agg(d,4000+s,**CFG[m]); tew=np.isin(DIST,te); p[tew]=allocate(lam,tew)[tew]
            r=dict(setting='district_totals',frac=frac,model=m,seed=s,**metrics(p)); rows.append(r); print(r,flush=True)
R=pd.DataFrame(rows); R.to_csv(f'{O}/05_scarcity_granularity.csv',index=False)
print(R.groupby(['setting','frac','model']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
