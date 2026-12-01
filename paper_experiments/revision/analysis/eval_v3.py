"""[revision v3 of scripts/13_eval_two_part.py] Changes: (1) the S1 rows come from the re-estimated S1 model with a
totals-only offset (R1.5, revision/outputs/tv_s1fix_preds.csv, renamed twopart_gnn_S1); (2) the coverage-gap AUC and the
admin Spearman are computed for the expected census count lambda = pi*mu (the scorer chosen by nested selection, R1.3)
and, separately, for mu (columns *_mu). Writes revision/outputs/eval_v3.csv.
Evaluate the two-part model (seed-ensembled) on scoring wards.
 A. Coverage: AUC of pi for 'ward enumerated by the SBR census' (pooled, within-district mean).
 B. Census counts: MAE / Spearman of allocated lambda, overall and by enumeration subset (as in round 3).
 C. Activity validation against administrative-source records (Results='New'; TRA/CIP/EES), which do not depend
    on census enumeration: Spearman(score, admin count) over all scoring wards; AUC for admin>0 among wards the
    census did NOT enumerate (the coverage-gap test).
Region-block bootstrap (1,000 draws, seed 2026) for differences vs the rule.
usage: python3 13_eval_two_part.py"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, re, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import DIST, REG, EVAL, O
P=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0)
Q=pd.read_csv(ROOT+'/revision/outputs/tv_s1fix_preds.csv',index_col=0)
P=P[[c for c in P.columns if not c.startswith('twopart_gnn_S1_')]]
for c in Q.columns:
    if c.startswith('twopart_sage_S1_offT_s') and not c.endswith('_raw'): P[c.replace('twopart_sage_S1_offT','twopart_gnn_S1')]=Q[c]
yc=P.yc.values; en=P.enum.values.astype(int); ad=P.admin.values
models=sorted({re.sub(r'_s\d+_lam$','',c) for c in P.columns if re.search(r'_s\d+_lam$',c)})
def ens(m,k): return P[[c for c in P.columns if re.fullmatch(re.escape(m)+r'_s\d+_'+k,c)]].mean(1).values
S={'rule':dict(lam=P.rule_alloc.values,cov=P.rule.values,act=P.rule.values)}
for m in models:
    two=not m.startswith('onepart')
    S[m]=dict(lam=ens(m,'lam'),cov=ens(m,'pi') if two else ens(m,'lam'),act=ens(m,'pi')*ens(m,'mu') if two else ens(m,'mu'),mu=ens(m,'mu'))
S['rule']['mu']=P.rule.values
ev=np.where(EVAL)[0]; pos=pd.Series(en).groupby(DIST).transform('mean').values
def wd_auc(score,idx):
    v=[]
    for d in np.unique(DIST[idx]):
        i=idx[DIST[idx]==d]
        if 0<en[i].sum()<len(i): v.append(roc_auc_score(en[i],score[i]))
    return np.mean(v)
def stats(s,idx):
    full=idx[pos[idx]>=0.9]; part=idx[pos[idx]<0.9]; ne=idx[en[idx]==0]
    r=[roc_auc_score(en[idx],s['cov'][idx]), wd_auc(s['cov'],idx),
       np.mean(abs(s['lam'][idx]-yc[idx])), spearmanr(s['lam'][idx],yc[idx])[0],
       np.mean(abs(s['lam'][full]-yc[full])), np.mean(abs(s['lam'][part]-yc[part])),
       spearmanr(s['act'][idx],ad[idx])[0], spearmanr(s['lam'][idx],ad[idx])[0],
       roc_auc_score((ad[ne]>0).astype(int),s['act'][ne]), spearmanr(s['act'][ne],ad[ne])[0],
       roc_auc_score((ad[ne]>0).astype(int),s['mu'][ne]), spearmanr(s['mu'][idx],ad[idx])[0]]
    return np.array(r)
COLS=['cov_AUC','cov_AUC_within_district','census_MAE','census_spearman','census_MAE_full_enum','census_MAE_part_enum',
      'activity_spearman_vs_admin(lambda_raw)','allocated_count_spearman_vs_admin','gap_AUC_admin_in_unenumerated','gap_spearman_admin_in_unenumerated','gap_AUC_mu','activity_spearman_vs_admin(mu)']
rng=np.random.default_rng(2026); R=np.unique(REG[ev])
boots=[np.concatenate([ev[REG[ev]==r] for r in rng.choice(R,len(R))]) for _ in range(1000)]
base=stats(S['rule'],ev); bb=np.array([stats(S['rule'],i) for i in boots])
rows=[]
for m,s in S.items():
    pt=stats(s,ev); row=dict(model=m,**dict(zip(COLS,pt)))
    if m!='rule':
        dd=np.array([stats(s,i) for i in boots])-bb
        for j,c in enumerate(COLS): row['d_'+c]=f'{pt[j]-base[j]:+.3f} [{np.percentile(dd[:,j],2.5):+.3f}, {np.percentile(dd[:,j],97.5):+.3f}]'
    rows.append(row)
T=pd.DataFrame(rows); T.to_csv(ROOT+'/revision/outputs/eval_v3.csv',index=False)
pd.set_option('display.width',300,'display.max_columns',40)
print(T[['model']+COLS].round(3).to_string()); print(T[['model']+[c for c in T.columns if c.startswith('d_')]].to_string())
ne=ev[en[ev]==0]; print('scoring wards',len(ev),'| not enumerated',len(ne),'| of which admin>0',int((ad[ne]>0).sum()))
