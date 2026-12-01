"""R1.3: coverage-gap scorer chosen without test-region labels.
Candidates (out-of-fold predictions in outputs/12_two_part_preds.csv, seed-ensembled): rule weight, one-part lambda,
two-part S1 mu, two-part S2 mu, two-part S2 lambda (raw pi*mu), two-part+context S2 mu.
For each outer fold k: compute the gap AUC (admin records > 0 among unenumerated scoring wards) of every candidate on the
wards of the other four folds; pick the best; score fold k with it. Scores are converted to percentile ranks within
each fold before pooling, for every scorer including the rule. Region-block bootstrap (1,000, seed 2026) of the pooled
AUC difference vs the rule. Writes revision/outputs/r1_3_gap_selection.csv and r1_3_gap_choices.csv."""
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
P=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0)
def ens(m,k): return P[[c for c in P.columns if c.startswith(m+'_s') and c.endswith('_'+k)]].mean(1).values
C={'rule':P.rule.values,'onepart_lambda':ens('onepart_gnn','mu'),'twopart_S1_mu':ens('twopart_gnn_S1','mu'),
   'twopart_S2_mu':ens('twopart_gnn_S2','mu'),'twopart_S2_lambda':ens('twopart_gnn_S2','pi')*ens('twopart_gnn_S2','mu'),
   'twopart_ctx_S2_mu':ens('twopart_gnnhier_S2','mu')}
assert np.allclose(ens('onepart_gnn','mu')[EVAL],P[[c for c in P.columns if c.startswith('onepart_gnn_s') and c.endswith('_mu')]].mean(1).values[EVAL])
en=P.enum.values; ad=P.admin.values; FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
ne=np.where(EVAL&(en==0))[0]; lab=(ad>0).astype(int)
fold_of=np.full(len(DIST),-1)
for k,(tr,te) in enumerate(FOLDS): fold_of[np.isin(DIST,te)]=k
def pct(score):   # percentile rank within fold, over unenumerated scoring wards
    out=np.full(len(score),np.nan)
    for k in range(5):
        i=ne[fold_of[ne]==k]; out[i]=rankdata(score[i])/len(i)
    return out
PC={c:pct(v) for c,v in C.items()}
sel=np.full(len(DIST),np.nan); choices=[]
for k in range(5):
    inner=ne[fold_of[ne]!=k]; outer=ne[fold_of[ne]==k]
    aucs={c:roc_auc_score(lab[inner],PC[c][inner]) for c in C}
    best=max([c for c in C if c!='rule'],key=lambda c:aucs[c]); sel[outer]=PC[best][outer]
    choices.append(dict(fold=k,chosen=best,**{f'inner_auc_{c}':round(a,3) for c,a in aucs.items()},outer_auc_chosen=roc_auc_score(lab[outer],PC[best][outer]),n_outer=len(outer)))
CH=pd.DataFrame(choices); CH.to_csv(f'{OUT}/r1_3_gap_choices.csv',index=False); print(CH.to_string())
rng=np.random.default_rng(2026); R=np.unique(REG[ne])
boots=[np.concatenate([ne[REG[ne]==r] for r in rng.choice(R,len(R))]) for _ in range(1000)]
def auc(s,i): return roc_auc_score(lab[i],s[i])
base=auc(PC['rule'],ne); bb=np.array([auc(PC['rule'],i) for i in boots]); rows=[]
for name,s in [('nested_selection',sel)]+[(c,PC[c]) for c in C]:
    pt=auc(s,ne); row=dict(scorer=name,gap_AUC_pooled_fold_percentiles=pt,n=len(ne),n_pos=int(lab[ne].sum()))
    if name!='rule':
        dd=np.array([auc(s,i) for i in boots])-bb; row['d_vs_rule']=f'{pt-base:+.3f} [{np.percentile(dd,2.5):+.3f}, {np.percentile(dd,97.5):+.3f}]'
    rows.append(row)
G=pd.DataFrame(rows); G.to_csv(f'{OUT}/r1_3_gap_selection.csv',index=False); print(G.to_string())
