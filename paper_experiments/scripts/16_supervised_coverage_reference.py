"""Reference: LightGBM classifier trained on WARD enumeration labels (not available in deployment), with the ward
features plus neighbour means, same region folds. Gives the supervised ceiling for coverage AUC. Seed 1."""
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
from lib_ds import X, N, DIST, ND, DREG, W, O, EVAL
yc=(W.n-W.new_admin.fillna(0)).clip(lower=0).values; en=(yc>0).astype(int)
Xn=np.hstack([X,torch.sparse.mm(L.A,torch.tensor(X)).numpy()]); p=np.zeros(N)
for tr,te in GroupKFold(5).split(np.arange(ND),groups=DREG):
    trw=np.isin(DIST,tr[L.DIST_OK[tr]]); tw=np.isin(DIST,te)
    m=lgb.train(dict(objective='binary',verbose=-1,seed=1,learning_rate=0.05,num_leaves=31),lgb.Dataset(Xn[trw],en[trw]),300); p[tw]=m.predict(Xn[tw])
ev=np.where(EVAL)[0]
wd=[roc_auc_score(en[ev][DIST[ev]==d],p[ev][DIST[ev]==d]) for d in np.unique(DIST[ev]) if 0<en[ev][DIST[ev]==d].sum()<(DIST[ev]==d).sum()]
r=pd.DataFrame([dict(model='supervised_lgbm_ward_labels',cov_AUC=roc_auc_score(en[ev],p[ev]),cov_AUC_within_district=np.mean(wd))])
r.to_csv(f'{O}/16_supervised_coverage_reference.csv',index=False); print(r.round(3).to_string())
