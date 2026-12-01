"""Revision experiments (R1.2 backbones, R1.5 S1 offset, R1.7 sensitivity). Same training and folds as
scripts/12_two_part.py and scripts/18_backbones.py; backbone, width, depth, coverage-loss weight and offset rule
are parameters. Seeds SEED+s (SEED from the environment, 8000 = the seeds of the paper's main runs), 5 seeds.
Saves test-fold allocated lambda, pi, mu (and raw lambda) per seed to revision/outputs/tv_<preset>_preds.csv.
usage: SEED=8000 python3 train_variants.py <preset>   presets: backbones | s1fix | sens | attention"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import os, sys, time, numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupKFold
sys.path.insert(0,ROOT+'/scripts'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import lib_ds as L
from lib_ds import X, N, DIST, ND, DREG, W, sum_op, allocate
from lib_bb2 import NetB
ATT_KINDS=('gatv2','attsage','transconv','sage_datt')
SEED=int(os.environ.get('SEED','8000')); NS=5; OUT=ROOT+'/revision/outputs'
FOLDS=list(GroupKFold(5).split(np.arange(ND),groups=DREG))
yc=(W.n-W.new_admin.fillna(0)).clip(lower=0).values.astype(float); enum=(yc>0).astype(float)
Tc=np.bincount(DIST,weights=yc,minlength=ND); Kd=np.bincount(DIST,weights=enum,minlength=ND)
P=sum_op(DIST,ND)

def fit(train_d,seed,kind='sage',two_part=True,use_K=False,gamma=1.0,h=64,nl=2,offset='K',max_epochs=1500,lr=0.01,wd=1e-3,patience=100):
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    tr=np.where(train_d&L.DIST_OK)[0]; va=rng.choice(tr,max(2,int(.2*len(tr))),replace=False); trn=np.setdiff1d(tr,va)
    net=(__import__('lib_att').NetA(kind,h=h,L=nl,k_out=2 if two_part else 1) if kind in ATT_KINDS else NetB(kind,h=h,L=nl,k_out=2 if two_part else 1)); opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=wd)
    T=torch.tensor(Tc,dtype=torch.float32); K=torch.tensor(Kd,dtype=torch.float32)
    wtr=np.isin(DIST,trn)
    if two_part and offset=='K': off=float(np.log(Tc[trn].sum()/max(1,Kd[trn].sum())))   # records per enumerated ward (uses K_d)
    else: off=float(np.log(Tc[trn].sum()/wtr.sum()))                                      # records per ward (totals only)
    def heads():
        z=net()
        if two_part: pi=torch.sigmoid(z[:,0]); mu=torch.exp(torch.clamp(z[:,1]+off,max=12)); return pi,mu,pi*mu
        lam=torch.exp(torch.clamp(z[:,0]+off,max=12)); return None,lam,lam
    def loss(gs):
        pi,mu,lam=heads(); g=torch.tensor(gs)
        muT=torch.sparse.mm(P,lam[:,None]).squeeze(-1)
        l=((muT-T*torch.log(muT+1e-8))[g]).sum()/T[g].sum()
        if use_K:
            muK=torch.sparse.mm(P,pi[:,None]).squeeze(-1)
            l=l+gamma*((muK-K*torch.log(muK+1e-8))[g]).sum()/K[g].sum()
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
    fit.last_net=net   # kept for diagnostics (attention weights); no effect on training
    with torch.no_grad(): pi,mu,lam=heads()
    return (pi.numpy() if pi is not None else np.full(N,np.nan)),mu.numpy(),lam.numpy()

preset=sys.argv[1]; CFG={}
if preset=='backbones':
    for b in ['sage','gcn','gat','appnp','sgc','mlp','mlplag']:
        CFG[f'onepart_{b}']=dict(kind=b,two_part=False); CFG[f'twopart_{b}_S2']=dict(kind=b,two_part=True,use_K=True)
elif preset=='s1fix':
    CFG['twopart_sage_S1_offK']=dict(two_part=True,use_K=False,offset='K')
    CFG['twopart_sage_S1_offT']=dict(two_part=True,use_K=False,offset='T')
    CFG['twopart_sage_S2_offT']=dict(two_part=True,use_K=True,offset='T')
elif preset=='attention':   # extension experiment (20 Nov 2026): attention variants, see lib_att.py
    for b in ATT_KINDS:
        CFG[f'onepart_{b}']=dict(kind=b,two_part=False); CFG[f'twopart_{b}_S2']=dict(kind=b,two_part=True,use_K=True)
elif preset=='sens':
    for g in (0.5,2.0): CFG[f'twopart_S2_gamma{g}']=dict(two_part=True,use_K=True,gamma=g)
    for h in (32,128): CFG[f'twopart_S2_h{h}']=dict(two_part=True,use_K=True,h=h)
    for nl in (1,3): CFG[f'twopart_S2_L{nl}']=dict(two_part=True,use_K=True,nl=nl)
out={'yc':yc,'enum':enum,'admin':W.new_admin.fillna(0).values,'rule_alloc':allocate(L.RULE,np.ones(N,bool),tot=Tc),'rule':L.RULE}
for name,cfg in CFG.items():
    for s in range(NS):
        t0=time.time(); lam_a=np.zeros(N); pis=np.zeros(N); mus=np.zeros(N); raw=np.zeros(N)
        for tr,te in FOLDS:
            d=np.zeros(ND,bool); d[tr]=True; pi,mu,lam=fit(d,SEED+s,**cfg); tew=np.isin(DIST,te)
            lam_a[tew]=allocate(lam,tew,tot=Tc)[tew]; pis[tew]=pi[tew]; mus[tew]=mu[tew]; raw[tew]=lam[tew]
        out[f'{name}_s{s}_lam']=lam_a; out[f'{name}_s{s}_pi']=pis; out[f'{name}_s{s}_mu']=mus; out[f'{name}_s{s}_raw']=raw
        print(name,s,f'{time.time()-t0:.0f}s',flush=True)
pd.DataFrame(out,index=W.index).to_csv(f'{OUT}/tv_{preset}_preds.csv')
print('done')
