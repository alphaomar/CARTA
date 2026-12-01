"""Decision case: targeting business-registration drives.
Scenario: the statistics office publishes, per district, the number of establishments and the number not legally
registered (SBR Q7 = 2 'No'). It must choose wards for registration drives. We score how many truly unregistered
establishments fall in the k% of scoring wards ranked highest by each method (capture), against the best possible
choice (oracle capture). Same folds as rounds 1-2; 5 seeds.
usage: python3 08_registration_case.py <n_seeds>"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import *
NS=int(sys.argv[1]); FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
u=W.unregistered.fillna(0).values; Tu=np.bincount(DIST,weights=u,minlength=ND)
ev=np.where(EVAL)[0]
def capture(p,k):
    m=max(1,int(k*len(ev))); top=ev[np.argsort(-p[ev])[:m]]; best=ev[np.argsort(-u[ev])[:m]]
    return u[top].sum()/u[ev].sum(), u[top].sum()/u[best].sum()
def run(lam_fn,name,s):
    p=np.zeros(N)
    for tr,te in FOLDS:
        d=np.zeros(ND,bool); d[tr]=True; lam=lam_fn(d,6000+s); tew=np.isin(DIST,te); p[tew]=allocate(lam,tew,tot=Tu)[tew]
    return p
methods={'rule_sqrt_lights_x_bld':lambda d,s:RULE,
         'gnn_on_total_counts':lambda d,s:fit_agg(d,s,kind='gnn'),
         'gnn_unregistered_target':lambda d,s:fit_agg(d,s,kind='gnn',tasks=['unregistered']),
         'gnn_hier_mt_unregistered':lambda d,s:fit_agg(d,s,kind='gnn_hier',tasks=['unregistered','n','registered_yes','sec_trade','sec_services','sec_manuf']),
         'oracle_lgbm_on_ward_unregistered':None}
rows=[]; preds={}
for name,f in methods.items():
    for s in range(1 if name=='rule_sqrt_lights_x_bld' else NS):
        if name=='oracle_lgbm_on_ward_unregistered':
            import lightgbm as lgb
            def f2(d,seed):
                trw=np.isin(DIST,np.where(d&DIST_OK)[0]); pr=dict(objective='poisson',learning_rate=0.05,num_leaves=31,min_data_in_leaf=20,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,seed=seed,verbose=-1)
                return lgb.train(pr,lgb.Dataset(X[trw],u[trw]),300).predict(X)
            p=run(f2,name,s)
        else: p=run(f,name,s)
        preds[f'{name}_s{s}']=p
        r=dict(method=name,seed=s,MAE=float(np.mean(abs(p[ev]-u[ev]))))
        for k in (0.05,0.10,0.20): c,rel=capture(p,k); r[f'capture@{int(k*100)}']=c; r[f'rel_to_oracle@{int(k*100)}']=rel
        rows.append(r); print({a:(round(b,3) if isinstance(b,float) else b) for a,b in r.items()},flush=True)
# ensembles
P=pd.DataFrame(preds,index=W.index)
for name in methods:
    cs=[c for c in P.columns if c.startswith(name+'_s')]; p=P[cs].mean(1).values
    r=dict(method=name+'_ens',seed=-1,MAE=float(np.mean(abs(p[ev]-u[ev]))))
    for k in (0.05,0.10,0.20): c,rel=capture(p,k); r[f'capture@{int(k*100)}']=c; r[f'rel_to_oracle@{int(k*100)}']=rel
    rows.append(r)
R=pd.DataFrame(rows); R.to_csv(f'{O}/08_registration_case.csv',index=False); P.to_csv(f'{O}/08_registration_preds.csv')
print(R[R.seed==-1].round(3).to_string())
print('scoring wards',len(ev),'unregistered in scoring wards',int(u[ev].sum()))
