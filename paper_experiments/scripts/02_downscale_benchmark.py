"""Downscaling benchmark: learn ward-level establishment counts from district totals only.
Train: district totals of training regions (no ward labels). Test: allocate held-out districts' totals to wards,
score against hidden SBR 2024 ward counts, in well-linked districts (linked share >= 0.95).
Folds: 5-fold GroupKFold over regions (GID_1). Seeds: 5 per stochastic model.
usage: python3 02_downscale_benchmark.py [n_seeds]
"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, json, time, numpy as np, pandas as pd, torch, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr, pearsonr
torch.set_num_threads(2)
O=ROOT+'/outputs'; NS=int(sys.argv[1]) if len(sys.argv)>1 else 5
W=pd.read_csv(f'{O}/wards.csv',index_col=0); E=pd.read_csv(f'{O}/edges.csv')
q=pd.read_csv(f'{O}/district_linkage_quality.csv',index_col=0)
share=W.GID_2.map(q.linked_share); has=W.groupby('GID_2').n.transform('sum')>0
W['eval']=(share.fillna(1.0)>=0.95)&has
FEAT=['log_viirs23','log_viirs13','log_litpix23','log_bld_t30_23','log_bld_t50_23','log_bld_t70_23','log_bld_t50_16',
      'log_ghsl20','log_ghsl00','log_ghsl20_nres','log_wsf15','log_wsf00','log_area_km2','g_viirs','g_bld','g_ghsl','g_wsf',
      'log_dens_bld','deg']
X=W[FEAT].values.astype(np.float32); X=(X-X.mean(0))/(X.std(0)+1e-6)
y=W.n.values.astype(np.float64); N=len(W)
dist=pd.factorize(W.GID_2)[0]; ND=dist.max()+1
T=np.bincount(dist,weights=y,minlength=ND)
idx={g:i for i,g in enumerate(W.index)}
ei=np.array([[idx[a],idx[b]] for a,b in zip(E.a,E.b)]).T; ei=np.concatenate([ei,ei[::-1]],1)
deg=np.bincount(ei[0],minlength=N).astype(np.float32)
A=torch.sparse_coo_tensor(torch.tensor(ei),torch.tensor(1/np.maximum(deg[ei[0]],1)),(N,N)).coalesce()  # row-normalized mean
P=torch.sparse_coo_tensor(torch.tensor(np.vstack([dist,np.arange(N)])),torch.ones(N),(ND,N)).coalesce()  # ward->district sum
cnt_d=np.bincount(dist,minlength=ND).astype(np.float32)
Pm=torch.sparse_coo_tensor(torch.tensor(np.vstack([np.arange(N),dist])),torch.tensor(1/cnt_d[dist]),(N,ND)).coalesce()  # district mean -> ward

def allocate(lam,mask):
    lam=np.clip(lam,1e-12,None); s=np.bincount(dist,weights=lam*mask,minlength=ND)
    return np.where(mask,T[dist]*lam/np.maximum(s[dist],1e-12),0.0)

def metrics(p,m):
    t=y[m]; pp=p[m]
    wd=[spearmanr(pp[dist[m]==d],t[dist[m]==d])[0] for d in np.unique(dist[m]) if (dist[m]==d).sum()>=5 and t[dist[m]==d].std()>0]
    k=max(1,int(0.1*m.sum())); top_t=set(np.argsort(-t)[:k]); top_p=set(np.argsort(-pp)[:k])
    return dict(MAE=float(np.mean(abs(pp-t))),RMSE=float(np.sqrt(np.mean((pp-t)**2))),pearson=float(pearsonr(pp,t)[0]),
                spearman=float(spearmanr(pp,t)[0]),within_district_spearman=float(np.nanmean(wd)),top10_recall=len(top_t&top_p)/k)

# ---------------- models trained on district totals only ----------------
class Net(torch.nn.Module):
    def __init__(s,d,h=64,kind='mlp'):
        super().__init__(); s.kind=kind
        s.inp=torch.nn.Sequential(torch.nn.Linear(d,h),torch.nn.ReLU())
        if kind=='linear': s.lin=torch.nn.Linear(d,1)
        if kind in('gnn','gnn_hier'):
            s.l1s=torch.nn.Linear(h,h); s.l1n=torch.nn.Linear(h,h); s.l2s=torch.nn.Linear(h,h); s.l2n=torch.nn.Linear(h,h)
            if kind=='gnn_hier': s.h1=torch.nn.Linear(h,h); s.h2=torch.nn.Linear(h,h)
        s.out=torch.nn.Linear(h,1); s.drop=torch.nn.Dropout(0.1)
    def forward(s,x):
        if s.kind=='linear': return s.lin(x).squeeze(-1)
        h=s.inp(x)
        if s.kind in('gnn','gnn_hier'):
            for ls,ln,lh in ([(s.l1s,s.l1n,getattr(s,'h1',None)),(s.l2s,s.l2n,getattr(s,'h2',None))]):
                z=ls(h)+ln(torch.sparse.mm(A,h))
                if lh is not None: z=z+lh(torch.sparse.mm(Pm,torch.sparse.mm(P,h)))  # ward->district->ward context
                h=s.drop(torch.relu(z))+h
        return s.out(h).squeeze(-1)

def fit_agg(kind,train_d,seed,epochs=600,lr=0.01,wd=1e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    net=Net(X.shape[1],kind=kind); opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=wd)
    xt=torch.tensor(X); Tt=torch.tensor(T,dtype=torch.float32); md=torch.tensor(train_d)
    off=float(np.log(T[train_d].sum()/np.isin(dist,np.where(train_d)[0]).sum()))
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        lam=torch.exp(torch.clamp(net(xt)+off,max=12)); mu=torch.sparse.mm(P,lam[:,None]).squeeze(-1)
        loss=((mu-Tt*torch.log(mu+1e-8))[md]).sum()/Tt[md].sum()
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return torch.exp(torch.clamp(net(xt)+off,max=12)).numpy()

def fit_lgb_em(train_d,seed,iters=8):
    trw=np.isin(dist,np.where(train_d)[0]); lam=np.exp(X[:,FEAT.index('log_bld_t50_23')])+np.exp(X[:,FEAT.index('log_viirs23')])
    params=dict(objective='poisson',learning_rate=0.05,num_leaves=31,min_data_in_leaf=20,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,seed=seed,verbose=-1)
    for it in range(iters):
        pseudo=allocate(lam,trw)  # E-step: expected ward counts given district totals
        mdl=lgb.train(params,lgb.Dataset(X[trw],pseudo[trw]),300)
        lam=mdl.predict(X)
    return lam

def fit_lgb_oracle(train_d,seed):
    trw=np.isin(dist,np.where(train_d)[0])
    params=dict(objective='poisson',learning_rate=0.05,num_leaves=31,min_data_in_leaf=20,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,seed=seed,verbose=-1)
    return lgb.train(params,lgb.Dataset(X[trw],y[trw]),300).predict(X)

RULES={'equal':np.ones(N),'area':W.area_km2.values,'lights':W.viirs23.clip(lower=0).values,'buildings':W.bld_t50_23.values,
       'ghsl_built':W.ghsl20.values,'sqrt_lights_x_bld':np.sqrt(W.viirs23.clip(lower=0).values*W.bld_t50_23.values)}
MODELS={'agg_poisson_linear':lambda d,s:fit_agg('linear',d,s,lr=0.03),'agg_mlp':lambda d,s:fit_agg('mlp',d,s),
        'agg_lgbm_em':fit_lgb_em,'agg_gnn':lambda d,s:fit_agg('gnn',d,s),'agg_gnn_hier':lambda d,s:fit_agg('gnn_hier',d,s),
        'oracle_lgbm_supervised':fit_lgb_oracle}
gkf=GroupKFold(n_splits=5); reg=pd.factorize(W.GID_1)[0]
dreg=np.zeros(ND,int); dreg[dist]=reg
rows=[]; preds={}
evalm=W['eval'].values
for name,w in RULES.items():
    p=allocate(w,np.ones(N,bool)); preds[name]=p
    rows.append(dict(model=name,seed=0,**metrics(p,evalm)))
for name,f in MODELS.items():
    for s in range(NS):
        t0=time.time(); p=np.zeros(N)
        for tr,te in gkf.split(np.arange(ND),groups=dreg):
            train_d=np.zeros(ND,bool); train_d[tr]=True
            lam=f(train_d,1000+s); tew=np.isin(dist,te)
            p[tew]=allocate(lam,tew)[tew]
        preds[f'{name}_s{s}']=p
        r=dict(model=name,seed=s,**metrics(p,evalm)); rows.append(r); print(name,s,{k:round(v,3) for k,v in r.items() if isinstance(v,float)},f'{time.time()-t0:.0f}s',flush=True)
R=pd.DataFrame(rows); R.to_csv(f'{O}/02_benchmark_per_seed.csv',index=False)
S=R.groupby('model').agg(['mean','std']).drop(columns='seed'); S.columns=[f'{a}_{b}' for a,b in S.columns]
S=S.sort_values('MAE_mean'); S.to_csv(f'{O}/02_benchmark_summary.csv')
pd.DataFrame(preds,index=W.index).assign(y=y,eval=evalm,GID_2=W.GID_2.values,GID_1=W.GID_1.values).to_csv(f'{O}/02_predictions.csv')
print(S.round(3).to_string())
print('eval wards',int(evalm.sum()),'eval districts',int(W[evalm].GID_2.nunique()))
