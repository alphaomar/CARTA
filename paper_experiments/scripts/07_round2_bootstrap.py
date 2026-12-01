"""Seed-ensembles of round-2 models; region-block bootstrap (1,000 draws, seed 2026) of paired differences vs the rule."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import y, DIST, REG, EVAL, O
P=pd.read_csv(f'{O}/04_main_preds_all.csv',index_col=0)
names=sorted({c.rsplit('_s',1)[0] for c in P.columns if '_s' in c and c[-1].isdigit()})
E={'rule_sqrt_lights_x_bld':P['rule_sqrt_lights_x_bld'].values}
for n in names: E[n]=P[[c for c in P.columns if c.rsplit('_s',1)[0]==n]].mean(1).values
ev=np.where(EVAL)[0]; t=y[ev]; reg=REG[ev]; d=DIST[ev]
def met(p,i):
    tt=t[i]; pp=p[i]; k=max(1,int(.1*len(i))); dd=d[i]
    wd=[spearmanr(pp[dd==g],tt[dd==g])[0] for g in np.unique(dd) if (dd==g).sum()>=5 and tt[dd==g].std()>0 and pp[dd==g].std()>0]
    return np.array([np.mean(abs(pp-tt)),spearmanr(pp,tt)[0],np.nanmean(wd),len(set(np.argsort(-tt)[:k])&set(np.argsort(-pp)[:k]))/k])
rng=np.random.default_rng(2026); R=np.unique(reg); boots=[]
for b in range(1000):
    rs=rng.choice(R,len(R)); boots.append(np.concatenate([np.where(reg==r)[0] for r in rs]))
base={k:v[ev] for k,v in E.items()}; allr=np.arange(len(ev)); rows=[]
bm=[met(base['rule_sqrt_lights_x_bld'],i) for i in boots]
for k in E:
    pt=met(base[k],allr); dd=np.array([met(base[k],i)-bm[j] for j,i in enumerate(boots)])
    r=dict(model=k,MAE=pt[0],spearman=pt[1],within_d_spearman=pt[2],top10=pt[3])
    for j,nm in enumerate(['MAE','spearman','within_d_spearman','top10']):
        r[f'd_{nm}']=pt[j]-met(base['rule_sqrt_lights_x_bld'],allr)[j]; r[f'd_{nm}_lo']=np.percentile(dd[:,j],2.5); r[f'd_{nm}_hi']=np.percentile(dd[:,j],97.5)
    rows.append(r)
out=pd.DataFrame(rows).sort_values('MAE'); out.to_csv(f'{O}/07_round2_ensemble_bootstrap.csv',index=False)
print(out.round(3).to_string())
