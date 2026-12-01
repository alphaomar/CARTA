"""Round 2 main comparison. Same fold partition as round 1 (GroupKFold over districts grouped by region).
usage: python3 04_round2_main.py <n_seeds> [model names comma-separated]"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import *
NS=int(sys.argv[1]); only=sys.argv[2].split(',') if len(sys.argv)>2 else None
FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
M={'rf_dasymetric':lambda d,s:fit_rf_dasymetric(d,s),
   'agg_poisson_linear':lambda d,s:fit_agg(d,s,kind='linear',lr=0.03),
   'agg_gnn':lambda d,s:fit_agg(d,s,kind='gnn'),
   'agg_gnn_hier':lambda d,s:fit_agg(d,s,kind='gnn_hier'),
   'agg_gnn_hier_offset':lambda d,s:fit_agg(d,s,kind='gnn_hier',offset_rule=True),
   'agg_gnn_hier_multitask':lambda d,s:fit_agg(d,s,kind='gnn_hier',multitask=True),
   'agg_gnn_hier_offset_multitask':lambda d,s:fit_agg(d,s,kind='gnn_hier',offset_rule=True,multitask=True),
   'agg_mlp_offset_multitask':lambda d,s:fit_agg(d,s,kind='mlp',offset_rule=True,multitask=True),
   'oracle_lgbm_supervised':lambda d,s:fit_lgb_oracle(d,s)}
if only: M={k:v for k,v in M.items() if k in only}
rows=[]; preds={'rule_sqrt_lights_x_bld':allocate(RULE,np.ones(N,bool))}
rows.append(dict(model='rule_sqrt_lights_x_bld',seed=0,**metrics(preds['rule_sqrt_lights_x_bld'])))
for name,f in M.items():
    for s in range(NS):
        t0=time.time(); p=np.zeros(N)
        for tr,te in FOLDS:
            d=np.zeros(ND,bool); d[tr]=True; lam=f(d,2000+s); tew=np.isin(DIST,te); p[tew]=allocate(lam,tew)[tew]
        preds[f'{name}_s{s}']=p; r=dict(model=name,seed=s,**metrics(p)); rows.append(r)
        print(name,s,{k:round(v,3) for k,v in r.items() if isinstance(v,float)},f'{time.time()-t0:.0f}s',flush=True)
tag='_'.join(only) if only else 'all'
R=pd.DataFrame(rows); R.to_csv(f'{O}/04_main_per_seed_{tag}.csv',index=False)
pd.DataFrame(preds,index=W.index).to_csv(f'{O}/04_main_preds_{tag}.csv')
print(R.groupby('model').mean(numeric_only=True).drop(columns='seed').sort_values('MAE').round(3).to_string())
