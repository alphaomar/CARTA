"""R1.6: paired region-block bootstrap (1,000 draws, seed 2026) for two comparisons the v2 text left untested.
(a) Two-part S2 coverage AUC minus the supervised LightGBM reference (trained on ward labels; same code as
    scripts/16_supervised_coverage_reference.py, seed 1), pooled and within-district.
(b) Two-part S2 minus one-part GNN, ward MAE of allocated census counts: all, fully enumerated, partly enumerated.
Inputs: outputs/12_two_part_preds.csv. Writes revision/outputs/r1_6_paired.csv and r1_6_supervised_preds.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd, torch, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0,ROOT+'/scripts'); import lib_ds as L
from lib_ds import X, N, DIST, ND, DREG, REG, EVAL, O
OUT=ROOT+'/revision/outputs'
P=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0); yc=P.yc.values; en=P.enum.values.astype(int)
Xn=np.hstack([X,torch.sparse.mm(L.A,torch.tensor(X)).numpy()]); sup=np.zeros(N)
for tr,te in GroupKFold(5).split(np.arange(ND),groups=DREG):
    trw=np.isin(DIST,tr[L.DIST_OK[tr]]); tw=np.isin(DIST,te)
    m=lgb.train(dict(objective='binary',verbose=-1,seed=1,learning_rate=0.05,num_leaves=31),lgb.Dataset(Xn[trw],en[trw]),300); sup[tw]=m.predict(Xn[tw])
pd.DataFrame({'supervised_p':sup},index=P.index).to_csv(f'{OUT}/r1_6_supervised_preds.csv')
def ens(m,k): return P[[c for c in P.columns if c.startswith(m+'_s') and c.endswith('_'+k)]].mean(1).values
pi2=ens('twopart_gnn_S2','pi'); y2=ens('twopart_gnn_S2','lam'); y1=ens('onepart_gnn','lam')
ev=np.where(EVAL)[0]; pos=pd.Series(en).groupby(DIST).transform('mean').values
def wd(s,idx):
    v=[roc_auc_score(en[i],s[i]) for d in np.unique(DIST[idx]) for i in [idx[DIST[idx]==d]] if 0<en[i].sum()<len(i)]
    return np.mean(v)
def cov(s,i): return np.array([roc_auc_score(en[i],s[i]),wd(s,i)])
def mae(y,i):
    f=i[pos[i]>=0.9]; p=i[pos[i]<0.9]
    return np.array([np.mean(abs(y[i]-yc[i])),np.mean(abs(y[f]-yc[f])),np.mean(abs(y[p]-yc[p]))])
rng=np.random.default_rng(2026); R=np.unique(REG[ev])
boots=[np.concatenate([ev[REG[ev]==r] for r in rng.choice(R,len(R))]) for _ in range(1000)]
rows=[]
for lab,f,a,b,names in [('S2 minus supervised reference',cov,pi2,sup,['coverage_AUC','coverage_AUC_within_district']),
                        ('two-part S2 minus one-part',mae,y2,y1,['MAE_all','MAE_full','MAE_part'])]:
    pa,pb=f(a,ev),f(b,ev); dd=np.array([f(a,i)-f(b,i) for i in boots])
    for j,n in enumerate(names):
        rows.append(dict(comparison=lab,metric=n,first=pa[j],second=pb[j],diff=pa[j]-pb[j],ci_lo=np.percentile(dd[:,j],2.5),ci_hi=np.percentile(dd[:,j],97.5)))
D=pd.DataFrame(rows); D.to_csv(f'{OUT}/r1_6_paired.csv',index=False); print(D.round(3).to_string())
