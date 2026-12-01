"""[attention extension] Generic paired comparison. usage: paired_generic.py PREDS_A.csv PREDS_B.csv OUT.csv a1:b1 a2:b2 ...
Models a_k are read from PREDS_A, b_k from PREDS_B (same wards, folds and seeds). Original R1.2 docstring:
R1.2 (supplement): paired region-block bootstrap (1,000 draws, seed 2026) of mean-aggregation HAGNN-S2 minus
(a) the no-graph network on neighbour-lagged features [X, AX, A^2X] and (b) GAT, both two-part S2, and of the one-part
mean-aggregation model minus the one-part lagged-feature network. Metrics: coverage AUC, census MAE, gap AUC (lambda).
Input: revision/outputs/tv_backbones_preds.csv. Writes revision/outputs/r1_2_paired.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import DIST, REG, EVAL
PA=pd.read_csv(sys.argv[1],index_col=0); PB=pd.read_csv(sys.argv[2],index_col=0); P=PA
yc=P.yc.values; en=P.enum.values.astype(int); ad=P.admin.values; ev=np.where(EVAL)[0]
def ens(m,k,D=None):
    D=P if D is None else D; return D[[c for c in D.columns if re.fullmatch(re.escape(m)+r'_s\d+_'+k,c)]].mean(1).values
def S(m,D):
    two=m.startswith('twopart'); lam=ens(m,'lam',D)
    return dict(lam=lam,cov=ens(m,'pi',D) if two else ens(m,'mu',D),gap=ens(m,'pi',D)*ens(m,'mu',D) if two else ens(m,'mu',D))
def st(s,i):
    ne=i[en[i]==0]
    return np.array([roc_auc_score(en[i],s['cov'][i]),np.mean(abs(s['lam'][i]-yc[i])),roc_auc_score((ad[ne]>0).astype(int),s['gap'][ne])])
rng=np.random.default_rng(2026); R=np.unique(REG[ev])
boots=[np.concatenate([ev[REG[ev]==r] for r in rng.choice(R,len(R))]) for _ in range(1000)]
rows=[]
for pair in sys.argv[4:]:
    a,b=pair.split(':'); A,B=S(a,PA),S(b,PB); d0=st(A,ev)-st(B,ev); dd=np.array([st(A,i)-st(B,i) for i in boots])
    for j,mname in enumerate(['coverage_AUC','census_MAE','gap_AUC']):
        rows.append(dict(first=a,second=b,metric=mname,diff=d0[j],ci_lo=np.percentile(dd[:,j],2.5),ci_hi=np.percentile(dd[:,j],97.5)))
D=pd.DataFrame(rows); D.to_csv(sys.argv[3],index=False); print(D.round(3).to_string())
