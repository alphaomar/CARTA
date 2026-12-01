"""[18] Backbone comparison for CIGNet. Same training as 12_two_part.py, with the message-passing backbone swapped.
Original docstring of 12 follows.
Two-part (hurdle) graph model trained on district totals only.
Target: census-enumerated SBR 2024 records per ward, i.e. all records minus those added from administrative
sources (Results='New'). Each ward gets
  pi_i = P(ward enumerated by the SBR census)        (head 1, sigmoid)
  mu_i = expected records if enumerated (activity)    (head 2, exp)
  lambda_i = pi_i * mu_i                              (expected census records)
Supervision scenarios:
  S1: district totals of census records T_d only.
  S2: T_d plus K_d = number of enumerated wards per district (a coverage count the statistics office holds).
Baseline: one-part GNN trained on T_d (as in rounds 1-3, on the census-only target).
Same folds as before; 5 seeds. Saves per-seed lambda (allocated to T_d), pi and mu for evaluation (13_*.py).
usage: python3 12_two_part.py <n_seeds>"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, time, numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupKFold
sys.path.insert(0,ROOT+'/scripts'); import lib_ds as L
from lib_ds import X, N, DIST, ND, DREG, W, O, sum_op, mean_op, Net, allocate
from lib_backbones import NetB
NS=int(sys.argv[1]); FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
yc=(W.n-W.new_admin.fillna(0)).clip(lower=0).values.astype(float); enum=(yc>0).astype(float)
Tc=np.bincount(DIST,weights=yc,minlength=ND); Kd=np.bincount(DIST,weights=enum,minlength=ND)
P=sum_op(DIST,ND); M=mean_op(DIST,ND); xt=torch.tensor(X)

def fit(train_d,seed,kind='gnn',two_part=True,use_K=False,max_epochs=1500,lr=0.01,wd=1e-3,patience=100):
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    tr=np.where(train_d&L.DIST_OK)[0]; va=rng.choice(tr,max(2,int(.2*len(tr))),replace=False); trn=np.setdiff1d(tr,va)
    net=NetB(kind,k_out=2 if two_part else 1); opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=wd)
    T=torch.tensor(Tc,dtype=torch.float32); K=torch.tensor(Kd,dtype=torch.float32)
    wtr=np.isin(DIST,trn); off=float(np.log(Tc[trn].sum()/max(1,Kd[trn].sum()))) if two_part else float(np.log(Tc[trn].sum()/wtr.sum()))
    def heads():
        z=net(xt,P,M)
        if two_part: pi=torch.sigmoid(z[:,0]); mu=torch.exp(torch.clamp(z[:,1]+off,max=12)); return pi,mu,pi*mu
        lam=torch.exp(torch.clamp(z[:,0]+off,max=12)); return None,lam,lam
    def loss(gs):
        pi,mu,lam=heads(); g=torch.tensor(gs)
        muT=torch.sparse.mm(P,lam[:,None]).squeeze(-1)
        l=((muT-T*torch.log(muT+1e-8))[g]).sum()/T[g].sum()
        if use_K:
            muK=torch.sparse.mm(P,pi[:,None]).squeeze(-1)
            l=l+((muK-K*torch.log(muK+1e-8))[g]).sum()/K[g].sum()
        return l
    best=(np.inf,None); bad=0
    for ep in range(max_epochs):
        net.train(); opt.zero_grad(); l=loss(trn); l.backward(); opt.step()
        if ep%5==0:
            net.eval()
            with torch.no_grad(): lv=loss(va).item()
            if lv<best[0]-1e-6: best=(lv,{k:v.clone() for k,v in net.state_dict().items()}); bad=0
            else:
                bad+=5
                if bad>=patience: break
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad():
        pi,mu,lam=heads()
    return (pi.numpy() if pi is not None else np.full(N,np.nan)),mu.numpy(),lam.numpy()

BB=sys.argv[2].split(',') if len(sys.argv)>2 else ['sage','gcn','gat','appnp','sgc','mlp']
CFG={}
for b in BB:
    CFG[f'onepart_{b}']=dict(kind=b,two_part=False); CFG[f'twopart_{b}_S2']=dict(kind=b,two_part=True,use_K=True)
out={'yc':yc,'enum':enum,'admin':W.new_admin.fillna(0).values,'rule_alloc':allocate(L.RULE,np.ones(N,bool),tot=Tc),'rule':L.RULE}
for name,cfg in CFG.items():
    for s in range(NS):
        t0=time.time(); lam_a=np.zeros(N); pis=np.zeros(N); mus=np.zeros(N)
        for tr,te in FOLDS:
            d=np.zeros(ND,bool); d[tr]=True; pi,mu,lam=fit(d,9000+s,**cfg); tew=np.isin(DIST,te)
            lam_a[tew]=allocate(lam,tew,tot=Tc)[tew]; pis[tew]=pi[tew]; mus[tew]=mu[tew]
        out[f'{name}_s{s}_lam']=lam_a; out[f'{name}_s{s}_pi']=pis; out[f'{name}_s{s}_mu']=mus
        print(name,s,f'{time.time()-t0:.0f}s',flush=True)
pd.DataFrame(out,index=W.index).to_csv(f'{O}/18_backbones_preds_{"_".join(BB)}.csv')
print('done')
