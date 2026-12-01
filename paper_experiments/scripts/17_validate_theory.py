"""Numerical checks of the propositions in Section 5 (theory). Seed 1717. Writes outputs/17_theory_checks.csv.
C1 allocation: sum preservation, non-negativity, invariance to district-level rescaling (Prop. 3).
C2 Poisson aggregation and multinomial thinning: T_d ~ Poisson(Lambda_d) and E[y_i | T_d] = T_d p_i (Prop. 1).
C3 gradient identity: grad of aggregate NLL == grad of ward Poisson NLL at the allocated pseudo-counts (Prop. 2).
C4 non-identifiability: S1 loss invariant to (pi,mu)->(g pi, mu/g); S2 loss invariant to within-district swaps (Prop. 4).
C5 quasi-likelihood: the K_d score has mean zero at the true pi although K_d is Poisson-binomial (Prop. 5).
C6 conformal: ward-exchangeable calibration attains 1-alpha; district-clustered calibration varies more (Prop. 6)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0,ROOT+'/scripts')
import lib_ds as L
from lib_ds import N, DIST, ND, W, O, EVAL, allocate, sum_op
from lib_backbones import NetB
rng=np.random.default_rng(1717); torch.manual_seed(1717); rows=[]
def add(check,stat,value,tol,ok): rows.append(dict(check=check,statistic=stat,value=value,tolerance=tol,passed=bool(ok)))
P12=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0)
yc=P12.yc.values; Tc=np.bincount(DIST,weights=yc,minlength=ND)
lam=P12[[c for c in P12.columns if c.startswith('twopart_gnn_S2_s') and c.endswith('_lam')]].mean(1).values
# ---- C1
alloc=allocate(lam,np.ones(N,bool),tot=Tc)
err=np.abs(np.bincount(DIST,weights=alloc,minlength=ND)-Tc).max(); add('C1 allocation','max |sum_i yhat_i - T_d|',err,1e-6,err<1e-6)
add('C1 allocation','min yhat_i',alloc.min(),0,alloc.min()>=0)
c=np.exp(rng.normal(0,2,ND)); alloc2=allocate(lam*c[DIST],np.ones(N,bool),tot=Tc)
d=np.abs(alloc-alloc2).max(); add('C1 allocation','max change under lambda_i -> c_d lambda_i',d,1e-6,d<1e-6)
# ---- C2: one scoring district with moderate size
dd=[k for k in np.unique(DIST[EVAL]) if 8<=(DIST==k).sum()<=20][0]; ii=np.where(DIST==dd)[0]; lm=lam[ii]*3/ max(lam[ii].mean(),1e-9)
S=rng.poisson(lm,size=(400000,len(ii))); T=S.sum(1)
add('C2 Poisson aggregation','|mean(T)-Lambda|/Lambda',abs(T.mean()-lm.sum())/lm.sum(),0.01,abs(T.mean()-lm.sum())/lm.sum()<0.01)
add('C2 Poisson aggregation','|var(T)/mean(T)-1|',abs(T.var()/T.mean()-1),0.02,abs(T.var()/T.mean()-1)<0.02)
t0=int(round(lm.sum())); sel=S[T==t0]; emp=sel.mean(0); th=t0*lm/lm.sum()
e=np.abs(emp-th).max()/max(th.max(),1e-9); add('C2 multinomial thinning',f'max|E[y_i|T={t0}]-T p_i|/max(T p_i) (n={len(sel)})',e,0.03,e<0.03)
# ---- C3 gradient identity on a randomly initialised network
net=NetB('sage',k_out=1); net.eval(); Pd=sum_op(DIST,ND); Tt=torch.tensor(Tc,dtype=torch.float32); g=torch.tensor(np.where(L.DIST_OK)[0])
def lam_t(): return torch.exp(net()[:,0]+float(np.log(Tc.sum()/N)))
net.zero_grad(); l1=lam_t(); mu=torch.sparse.mm(Pd,l1[:,None]).squeeze(-1); la=((mu-Tt*torch.log(mu))[g]).sum(); la.backward()
g1=torch.cat([p.grad.flatten() for p in net.parameters()]).clone()
with torch.no_grad(): ps=allocate(lam_t().numpy(),np.ones(N,bool),tot=Tc)
mask=torch.tensor(np.isin(DIST,np.where(L.DIST_OK)[0]))
net.zero_grad(); l2=lam_t(); lw=((l2-torch.tensor(ps,dtype=torch.float32)*torch.log(l2))[mask]).sum(); lw.backward()
g2=torch.cat([p.grad.flatten() for p in net.parameters()])
r=(g1-g2).norm().item()/g1.norm().item(); add('C3 gradient identity','||grad L_agg - grad L_ward(pseudo)|| / ||grad L_agg||',r,1e-4,r<1e-4)
# ---- C4 non-identifiability
pi=np.clip(P12[[c for c in P12.columns if c.startswith('twopart_gnn_S2_s') and c.endswith('_pi')]].mean(1).values,1e-4,1-1e-4); mu_=lam/pi
Kd=np.bincount(DIST,weights=(yc>0).astype(float),minlength=ND)
def nll(p,m):
    Lm=np.bincount(DIST,weights=p*m,minlength=ND); Pm=np.bincount(DIST,weights=p,minlength=ND); ok=L.DIST_OK
    return ((Lm-Tc*np.log(Lm+1e-12))[ok]).sum()/Tc[ok].sum(), ((Pm-Kd*np.log(Pm+1e-12))[ok]).sum()/Kd[ok].sum()
gg=rng.uniform(0.2,1.0,N); a1,_=nll(pi,mu_); b1,_=nll(pi*gg,mu_/gg)
add('C4 S1 non-identifiability','|L_T(pi,mu) - L_T(g pi, mu/g)|',abs(a1-b1),1e-9,abs(a1-b1)<1e-9)
pi2=pi.copy(); mu2=mu_.copy(); swaps=0
for k in np.unique(DIST):
    ii=np.where(DIST==k)[0]
    if len(ii)>=2: j=rng.choice(ii,2,replace=False); pi2[j]=pi2[j[::-1]]; mu2[j]=mu2[j[::-1]]; swaps+=1
A=nll(pi,mu_); B=nll(pi2,mu2); dif=max(abs(A[0]-B[0]),abs(A[1]-B[1]))
add('C4 S2 non-identifiability',f'max loss change after {swaps} within-district swaps',dif,1e-9,dif<1e-9)
add('C4 S2 non-identifiability','share of wards whose pi changed',float((pi2!=pi).mean()),'>0',(pi2!=pi).mean()>0)
# ---- C5 quasi-likelihood score at the truth
dd_=np.where(L.DIST_OK)[0]; sc=[]; vr=[]
for b in range(4000):
    B_=rng.random(N)<pi; K=np.bincount(DIST,weights=B_.astype(float),minlength=ND); Pm=np.bincount(DIST,weights=pi,minlength=ND)
    dP=np.bincount(DIST,weights=pi*(1-pi),minlength=ND)  # dPi/ds for logit shift s
    sc.append(((1-K/Pm)*dP)[dd_].sum())
sc=np.array(sc); z=sc.mean()/(sc.std()/np.sqrt(len(sc)))
add('C5 quasi-likelihood','mean score / its standard error (should be ~N(0,1))',z,2.58,abs(z)<2.58)
Pm=np.bincount(DIST,weights=pi,minlength=ND); Vm=np.bincount(DIST,weights=pi*(1-pi),minlength=ND)
add('C5 quasi-likelihood','mean Var(K_d)/E(K_d) over districts (Poisson-binomial underdispersion)',float((Vm/Pm)[dd_].mean()),'<1',(Vm/Pm)[dd_].mean()<1)
# ---- C6 conformal: ward-level vs district-level calibration (all-records target, round-2 GNN ensemble)
P4=pd.read_csv(f'{O}/04_main_preds_all.csv',index_col=0); p=P4[[c for c in P4.columns if c.startswith('agg_gnn_s')]].mean(1).values
y=L.y; ev=np.where(EVAL)[0]; s=np.abs(y-p)/np.sqrt(p+1); a=0.1
def q(v): n=len(v); return np.quantile(v,min(1,np.ceil((n+1)*(1-a))/n))
cw=[];cd=[]; dists=np.unique(DIST[ev])
for b in range(500):
    cal=rng.choice(ev,288,replace=False); tst=np.setdiff1d(ev,cal); cw.append((s[tst]<=q(s[cal])).mean())
    cdd=rng.choice(dists,max(3,int(.1*len(dists))),replace=False); cal=ev[np.isin(DIST[ev],cdd)]; tst=ev[~np.isin(DIST[ev],cdd)]; cd.append((s[tst]<=q(s[cal])).mean())
cw=np.array(cw); cd=np.array(cd)
add('C6 conformal','mean coverage, ward-exchangeable calibration (288 wards)',cw.mean(),'>=0.90 - 0.01',cw.mean()>=0.89)
add('C6 conformal','sd of coverage, ward-exchangeable calibration',cw.std(),'reference',True)
add('C6 conformal','mean coverage, district-clustered calibration (10% of districts)',cd.mean(),'reference',True)
add('C6 conformal','sd of coverage, district-clustered calibration',cd.std(),'> ward-level sd',cd.std()>cw.std())
R=pd.DataFrame(rows); R.to_csv(f'{O}/17_theory_checks.csv',index=False); pd.set_option('display.width',220); print(R.to_string())
