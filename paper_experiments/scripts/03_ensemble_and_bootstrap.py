"""Seed-ensembles of the aggregate-trained models and region-block bootstrap of paired differences vs the best rule.
Input: outputs/02_predictions.csv. Seed 2026 for the bootstrap."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import numpy as np, pandas as pd
from scipy.stats import spearmanr
O=ROOT+'/outputs'
P=pd.read_csv(f'{O}/02_predictions.csv',index_col=0); P=P[P['eval']]
y=P.y.values; reg=pd.factorize(P.GID_1)[0]; dist=pd.factorize(P.GID_2)[0]
for m in ['agg_gnn_hier','agg_gnn','agg_poisson_linear','agg_lgbm_em','oracle_lgbm_supervised']:
    P[m+'_ens']=P[[f'{m}_s{s}' for s in range(5)]].mean(1)
def met(p,idx):
    t=y[idx]; pp=p[idx]; k=max(1,int(.1*len(idx)))
    return np.array([np.mean(abs(pp-t)),spearmanr(pp,t)[0],len(set(np.argsort(-t)[:k])&set(np.argsort(-pp)[:k]))/k])
cols=['sqrt_lights_x_bld','buildings','agg_poisson_linear_ens','agg_lgbm_em_ens','agg_gnn_ens','agg_gnn_hier_ens','oracle_lgbm_supervised_ens']
allidx=np.arange(len(y)); base=met(P['sqrt_lights_x_bld'].values,allidx)
rng=np.random.default_rng(2026); R=np.unique(reg); B=1000
boot={c:[] for c in cols}
for b in range(B):
    rs=rng.choice(R,len(R),replace=True); idx=np.concatenate([np.where(reg==r)[0] for r in rs])
    bm=met(P['sqrt_lights_x_bld'].values,idx)
    for c in cols: boot[c].append(met(P[c].values,idx)-bm)
rows=[]
for c in cols:
    pt=met(P[c].values,allidx); d=np.array(boot[c])
    rows.append(dict(model=c,MAE=pt[0],spearman=pt[1],top10_recall=pt[2],
        dMAE_vs_rule=pt[0]-base[0],dMAE_lo=np.percentile(d[:,0],2.5),dMAE_hi=np.percentile(d[:,0],97.5),
        dSpearman_vs_rule=pt[1]-base[1],dSp_lo=np.percentile(d[:,1],2.5),dSp_hi=np.percentile(d[:,1],97.5),
        dTop10_vs_rule=pt[2]-base[2],dTop_lo=np.percentile(d[:,2],2.5),dTop_hi=np.percentile(d[:,2],97.5)))
R_=pd.DataFrame(rows); R_.to_csv(f'{O}/03_ensemble_bootstrap.csv',index=False); print(R_.round(3).to_string())
