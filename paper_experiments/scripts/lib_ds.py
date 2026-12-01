"""Shared data, models and metrics for the downscaling experiments (round 2+)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import numpy as np, pandas as pd, torch, lightgbm as lgb
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor
torch.set_num_threads(2)
O=ROOT+'/outputs'
W=pd.read_csv(f'{O}/wards.csv',index_col=0); E=pd.read_csv(f'{O}/edges.csv')
q=pd.read_csv(f'{O}/district_linkage_quality.csv',index_col=0)
share=W.GID_2.map(q.linked_share); has=W.groupby('GID_2').n.transform('sum')>0
EVAL=((share.fillna(1.0)>=0.95)&has).values
FEAT=['log_viirs23','log_viirs13','log_litpix23','log_bld_t30_23','log_bld_t50_23','log_bld_t70_23','log_bld_t50_16',
      'log_ghsl20','log_ghsl00','log_ghsl20_nres','log_wsf15','log_wsf00','log_area_km2','g_viirs','g_bld','g_ghsl','g_wsf',
      'log_dens_bld','deg']
X=W[FEAT].values.astype(np.float32); X=(X-X.mean(0))/(X.std(0)+1e-6)
TASKS=['n','sec_manuf','sec_trade','sec_accom','sec_services','sec_public_social','sec_other','entry_2019_23']
Y=W[TASKS].values.astype(np.float64); y=Y[:,0]; N=len(W)
DIST=pd.factorize(W.GID_2)[0]; REG=pd.factorize(W.GID_1)[0]
ND=DIST.max()+1; NR=REG.max()+1
DREG=np.zeros(ND,int); DREG[DIST]=REG
RULE=np.sqrt(W.viirs23.clip(lower=0).values*W.bld_t50_23.values)
# districts whose totals can be trusted for training: positive total and >=95% of records linked (same as scoring set)
_Td=np.bincount(DIST,weights=y,minlength=ND)
DIST_OK=np.zeros(ND,bool); DIST_OK[np.unique(DIST[EVAL])]=True; DIST_OK&=_Td>0
idx={g:i for i,g in enumerate(W.index)}
_ei=np.array([[idx[a],idx[b]] for a,b in zip(E.a,E.b)]).T; _ei=np.concatenate([_ei,_ei[::-1]],1)
_deg=np.bincount(_ei[0],minlength=N).astype(np.float32)
A=torch.sparse_coo_tensor(torch.tensor(_ei),torch.tensor(1/np.maximum(_deg[_ei[0]],1)),(N,N)).coalesce()

def sum_op(g,ng):
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([g,np.arange(N)])),torch.ones(N),(ng,N)).coalesce()
def mean_op(g,ng):
    c=np.bincount(g,minlength=ng).astype(np.float32)
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([np.arange(N),g])),torch.tensor(1/c[g]),(N,ng)).coalesce()
P_D=sum_op(DIST,ND); M_D=mean_op(DIST,ND)

def allocate(lam,mask,g=DIST,ng=ND,tot=None):
    tot=np.bincount(g,weights=y,minlength=ng) if tot is None else tot
    lam=np.clip(lam,1e-12,None); s=np.bincount(g,weights=lam*mask,minlength=ng)
    return np.where(mask,tot[g]*lam/np.maximum(s[g],1e-12),0.0)

def metrics(p,m=EVAL):
    t=y[m]; pp=p[m]; d=DIST[m]
    wd=[spearmanr(pp[d==k],t[d==k])[0] for k in np.unique(d) if (d==k).sum()>=5 and t[d==k].std()>0 and pp[d==k].std()>0]
    k=max(1,int(0.1*m.sum())); tt=set(np.argsort(-t)[:k]); tp=set(np.argsort(-pp)[:k])
    return dict(MAE=float(np.mean(abs(pp-t))),RMSE=float(np.sqrt(np.mean((pp-t)**2))),pearson=float(pearsonr(pp,t)[0]),
                spearman=float(spearmanr(pp,t)[0]),within_district_spearman=float(np.nanmean(wd)) if wd else np.nan,
                top10_recall=len(tt&tp)/k)

class Net(torch.nn.Module):
    def __init__(s,d,h=64,kind='gnn_hier',k_out=1,drop=0.1):
        super().__init__(); s.kind=kind
        if kind=='linear': s.lin=torch.nn.Linear(d,k_out); return
        s.inp=torch.nn.Sequential(torch.nn.Linear(d,h),torch.nn.ReLU())
        s.L=torch.nn.ModuleList()
        if kind!='mlp':
            for _ in range(2):
                s.L.append(torch.nn.ModuleDict(dict(s=torch.nn.Linear(h,h),n=torch.nn.Linear(h,h),**({'h':torch.nn.Linear(h,h)} if kind=='gnn_hier' else {}))))
        s.out=torch.nn.Linear(h,k_out); s.drop=torch.nn.Dropout(drop)
    def forward(s,x,Pg=None,Mg=None):
        if s.kind=='linear': return s.lin(x)
        h=s.inp(x)
        for l in s.L:
            z=l['s'](h)+l['n'](torch.sparse.mm(A,h))
            if 'h' in l: z=z+l['h'](torch.sparse.mm(Mg,torch.sparse.mm(Pg,h)))
            h=s.drop(torch.relu(z))+h
        return s.out(h)

def fit_agg(train_groups,seed,g=DIST,ng=None,kind='gnn_hier',offset_rule=False,multitask=False,early_stop=True,
            max_epochs=1500,lr=0.01,wd=1e-3,h=64,drop=0.1,aux_w=0.5,patience=100,val_frac=0.2,tasks=None,tot_noise=0.0,drop_feats=None):
    """Fit on group totals only. train_groups: bool array over groups (g). Returns ward intensities (task 0)."""
    ng=g.max()+1 if ng is None else ng
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    cols=tasks if tasks is not None else (TASKS if multitask else ['n'])
    YY=W[cols].fillna(0).values.astype(np.float64); K=len(cols)
    Tg=np.stack([np.bincount(g,weights=YY[:,k],minlength=ng) for k in range(K)],1)
    if tot_noise>0: Tg=Tg*np.exp(rng.normal(0,tot_noise,(ng,1)))  # same multiplicative error for all tasks of a group
    XX=X if not drop_feats else X[:,[i for i,f in enumerate(FEAT) if not any(f.startswith(p) or p in f for p in drop_feats)]]
    ok=DIST_OK if (ng==ND and g is DIST) else (Tg[:,0]>0)
    tr=np.where(train_groups&ok)[0]
    if early_stop:
        va=rng.choice(tr,max(2,int(val_frac*len(tr))),replace=False); trn=np.setdiff1d(tr,va)
    else: va=np.array([],int); trn=tr
    Pg=sum_op(g,ng); Mg=mean_op(g,ng)
    net=Net(XX.shape[1],h=h,kind=kind,k_out=K,drop=drop); opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=wd)
    xt=torch.tensor(XX); Tt=torch.tensor(Tg,dtype=torch.float32)
    wards_tr=np.isin(g,trn)
    base=np.log(np.clip(Tg[trn].sum(0),1,None)/wards_tr.sum())
    off=torch.tensor(base,dtype=torch.float32)[None,:].repeat(N,1)
    if offset_rule:
        r=np.log(RULE+1e-3); r=r-np.mean(r[wards_tr]); off=off+torch.tensor(r,dtype=torch.float32)[:,None]
    wk=torch.tensor([1.0]+[aux_w]*(K-1))/torch.tensor(np.clip(Tg[trn].sum(0),1,None)/Tg[trn,0].sum(),dtype=torch.float32)
    def loss_on(lam,gs):
        mu=torch.sparse.mm(Pg,lam)
        return (((mu-Tt*torch.log(mu+1e-8))[gs])*wk).sum()/Tt[gs,0].sum()
    best=(np.inf,None); bad=0; gtr=torch.tensor(trn); gva=torch.tensor(va)
    for ep in range(max_epochs):
        net.train(); opt.zero_grad()
        lam=torch.exp(torch.clamp(net(xt,Pg,Mg)+off,max=12)); l=loss_on(lam,gtr); l.backward(); opt.step()
        if early_stop and ep%5==0:
            net.eval()
            with torch.no_grad():
                lv=loss_on(torch.exp(torch.clamp(net(xt,Pg,Mg)+off,max=12)),gva).item()
            if lv<best[0]-1e-6: best=(lv,{k:v.clone() for k,v in net.state_dict().items()}); bad=0
            else:
                bad+=5
                if bad>=patience: break
    if early_stop and best[1] is not None: net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad(): return torch.exp(torch.clamp(net(xt,Pg,Mg)+off,max=12))[:,0].numpy()

def fit_rf_dasymetric(train_groups,seed,g=DIST,ng=None):
    """WorldPop-style top-down RF: learn log density of group totals from group-aggregated covariates,
    predict at ward level from the same covariates computed per ward, weight = density x area."""
    ng=g.max()+1 if ng is None else ng
    raw=['viirs23','viirs13','litpix23','bld_t30_23','bld_t50_23','bld_t70_23','bld_t50_16','ghsl20','ghsl00','ghsl20_nres','wsf15','wsf00']
    R=W[raw].clip(lower=0).values; area=W.area_km2.values
    def feats(Rs,ar):
        d=np.log1p(Rs/ar[:,None]); gr=np.stack([np.log1p(Rs[:,0])-np.log1p(Rs[:,1]),np.log1p(Rs[:,4])-np.log1p(Rs[:,6]),
              np.log1p(Rs[:,7])-np.log1p(Rs[:,8]),np.log1p(Rs[:,10])-np.log1p(Rs[:,11])],1)
        return np.hstack([d,gr,np.log(ar)[:,None]])
    Rg=np.stack([np.bincount(g,weights=R[:,j],minlength=ng) for j in range(R.shape[1])],1); ag=np.bincount(g,weights=area,minlength=ng)
    T=np.bincount(g,weights=y,minlength=ng); ok=DIST_OK if (ng==ND and g is DIST) else (T>0); tr=np.where(train_groups&(ag>0)&ok)[0]
    rf=RandomForestRegressor(500,min_samples_leaf=2,max_features=0.5,random_state=seed,n_jobs=2)
    rf.fit(feats(Rg[tr],ag[tr]),np.log1p(T[tr]/ag[tr]))
    return np.expm1(rf.predict(feats(R,area))).clip(min=0)*area+1e-6

def fit_lgb_oracle(train_groups,seed,g=DIST):
    trw=np.isin(g,np.where(train_groups&DIST_OK)[0])
    p=dict(objective='poisson',learning_rate=0.05,num_leaves=31,min_data_in_leaf=20,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,seed=seed,verbose=-1)
    return lgb.train(p,lgb.Dataset(X[trw],y[trw]),300).predict(X)

def region_folds(n_splits=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=n_splits).split(np.arange(NR),groups=np.arange(NR)))  # folds over regions
