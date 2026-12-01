"""Re-score round-2 seed-ensembled predictions on scoring districts where >= 90% of wards have >= 1 register record
('fully enumerated' districts), to check that results are not driven by SBR enumeration coverage.
Region-block bootstrap of differences vs rule (1,000 draws, seed 2026)."""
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
pos=pd.Series(y>0).groupby(DIST).transform('mean').values
names=sorted({c.rsplit('_s',1)[0] for c in P.columns if '_s' in c and c[-1].isdigit()})
E={'rule_sqrt_lights_x_bld':P['rule_sqrt_lights_x_bld'].values}
for n in names: E[n]=P[[c for c in P.columns if c.rsplit('_s',1)[0]==n]].mean(1).values
out=[]
for label,mask in [('all scoring districts',EVAL),('fully enumerated (>=90% wards with records)',EVAL&(pos>=0.9)),('partly enumerated (<90%)',EVAL&(pos<0.9))]:
    ev=np.where(mask)[0]; t=y[ev]; reg=REG[ev]; d=DIST[ev]
    def met(p,i):
        tt=t[i]; pp=p[ev][i]; dd=d[i]; k=max(1,int(.1*len(i)))
        wd=[spearmanr(pp[dd==g],tt[dd==g])[0] for g in np.unique(dd) if (dd==g).sum()>=5 and tt[dd==g].std()>0 and pp[dd==g].std()>0]
        return np.array([np.mean(abs(pp-tt)),spearmanr(pp,tt)[0],np.nanmean(wd),len(set(np.argsort(-tt)[:k])&set(np.argsort(-pp)[:k]))/k])
    rng=np.random.default_rng(2026); R=np.unique(reg); boots=[np.concatenate([np.where(reg==r)[0] for r in rng.choice(R,len(R))]) for _ in range(1000)]
    al=np.arange(len(ev)); base=met(E['rule_sqrt_lights_x_bld'],al); bb=[met(E['rule_sqrt_lights_x_bld'],i) for i in boots]
    for k in ['rule_sqrt_lights_x_bld','agg_gnn','agg_gnn_hier_multitask','agg_poisson_linear','oracle_lgbm_supervised']:
        pt=met(E[k],al); dd_=np.array([met(E[k],i)-bb[j] for j,i in enumerate(boots)])
        r=dict(subset=label,wards=len(ev),districts=len(np.unique(d)),model=k,MAE=pt[0],spearman=pt[1],within_d=pt[2],top10=pt[3])
        for j,nm in enumerate(['MAE','spearman','within_d','top10']):
            r[f'd_{nm}']=pt[j]-base[j]; r[f'd_{nm}_ci']=f'[{np.percentile(dd_[:,j],2.5):+.3f}, {np.percentile(dd_[:,j],97.5):+.3f}]'
        out.append(r)
R=pd.DataFrame(out); R.to_csv(f'{O}/11_coverage_subset.csv',index=False)
pd.set_option('display.width',250); print(R[['subset','wards','districts','model','MAE','d_MAE','d_MAE_ci','spearman','d_spearman','d_spearman_ci','within_d','top10']].round(3).to_string())
