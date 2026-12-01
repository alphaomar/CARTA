"""R1.3 (supplement, added after the pre-specified run r1_3_gap_selection.py; reported as such):
gap AUC of the expected census count lambda = pi*mu of two-part models that do not use K_d, for the totals-only setting (R1.4).
Same metric as r1_3: AUC for admin records > 0 among unenumerated scoring wards, scores as within-fold percentiles,
region-block bootstrap (1,000, seed 2026) of the difference from the rule.
Inputs: outputs/12_two_part_preds.csv (S1 with the v2 offset), revision/outputs/tv_s1fix_preds.csv (S1/S2 with the
totals-only offset). Writes revision/outputs/r1_3b_gap_extra.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from scipy.stats import rankdata
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import DIST, REG, EVAL, ND, DREG, O
OUT=ROOT+'/revision/outputs'
P=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0); Q=pd.read_csv(f'{OUT}/tv_s1fix_preds.csv',index_col=0)
def ens(D,m,k): return D[[c for c in D.columns if c.startswith(m+'_s') and c.endswith('_'+k)]].mean(1).values
C={'rule':P.rule.values,
   'twopart_S1_lambda (v2 offset)':ens(P,'twopart_gnn_S1','pi')*ens(P,'twopart_gnn_S1','mu'),
   'twopart_S1_lambda (totals-only offset)':ens(Q,'twopart_sage_S1_offT','pi')*ens(Q,'twopart_sage_S1_offT','mu'),
   'twopart_S1_mu (totals-only offset)':ens(Q,'twopart_sage_S1_offT','mu'),
   'twopart_S2_lambda (totals-only offset)':ens(Q,'twopart_sage_S2_offT','pi')*ens(Q,'twopart_sage_S2_offT','mu')}
en=P.enum.values; ad=P.admin.values; lab=(ad>0).astype(int); FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
ne=np.where(EVAL&(en==0))[0]; fold_of=np.full(len(DIST),-1)
for k,(tr,te) in enumerate(FOLDS): fold_of[np.isin(DIST,te)]=k
def pct(score):
    out=np.full(len(score),np.nan)
    for k in range(5):
        i=ne[fold_of[ne]==k]; out[i]=rankdata(score[i])/len(i)
    return out
PC={c:pct(v) for c,v in C.items()}
rng=np.random.default_rng(2026); R=np.unique(REG[ne])
boots=[np.concatenate([ne[REG[ne]==r] for r in rng.choice(R,len(R))]) for _ in range(1000)]
def auc(s,i): return roc_auc_score(lab[i],s[i])
bb=np.array([auc(PC['rule'],i) for i in boots]); base=auc(PC['rule'],ne); rows=[]
for c in C:
    pt=auc(PC[c],ne); row=dict(scorer=c,gap_AUC_pooled_fold_percentiles=pt)
    if c!='rule':
        dd=np.array([auc(PC[c],i) for i in boots])-bb; row['d_vs_rule']=f'{pt-base:+.3f} [{np.percentile(dd,2.5):+.3f}, {np.percentile(dd,97.5):+.3f}]'
    rows.append(row)
G=pd.DataFrame(rows); G.to_csv(f'{OUT}/r1_3b_gap_extra.csv',index=False); print(G.to_string())
