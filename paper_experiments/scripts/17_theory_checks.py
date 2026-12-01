"""Numerical validation of the theoretical results (Section 5 of the manuscript).
Trains one two-part S2 model (fold 0, seed 8000) and checks each proposition on it. Seed 1717 for simulations.
Writes outputs/17_theory_checks.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, time, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
sys.argv=['x','1']; sys.path.insert(0,ROOT+'/scripts')
src=open(ROOT+'/scripts/12_two_part.py').read().split('CFG={')[0]; exec(src)   # loads data, fit(), FOLDS, yc, Tc, Kd, P, M
rng=np.random.default_rng(1717); rows=[]
def add(res,check,n,val,note=''): rows.append(dict(result=res,check=check,N=n,value=val,note=note))

# ---------- train one model and keep its raw outputs ----------
tr,te=FOLDS[0]; d=np.zeros(ND,bool); d[tr]=True
t0=time.time(); pi,mu,lam=fit(d,8000,kind='gnn',two_part=True,use_K=True); t_fit=time.time()-t0
pi=pi.astype(float); mu=mu.astype(float); lam=lam.astype(float)
torch.set_default_dtype(torch.float64)

# ---------- P1: aggregation and multinomial allocation ----------
# exact: allocation preserves totals
alloc=allocate(lam,np.ones(N,bool),tot=Tc)
add('P1(iii)','allocation preserves district totals: max |sum_i yhat_i - T_d|',ND,float(np.max(abs(np.bincount(DIST,weights=alloc,minlength=ND)-Tc))))
# Monte Carlo: E[y_i | T_d = t] = t * lambda_i / Lambda_d for a district (Poisson draws, conditioned on the modal total)
dd=int(np.argmax(np.bincount(DIST))); idx=np.where(DIST==dd)[0]; lam_d=lam[idx]/lam[idx].sum()*8.0   # rescaled to Lambda_d = 8
Y=rng.poisson(lam_d,size=(400000,len(idx))); T=Y.sum(1); t=int(np.bincount(T).argmax()); sel=Y[T==t]
emp=sel.mean(0); theo=t*lam_d/lam_d.sum()
add('P1(ii)','E[y_i|T_d=t] vs t*lambda_i/Lambda_d: max abs error (Monte Carlo)',len(sel),float(np.max(abs(emp-theo))),f'district with {len(idx)} wards, t={t}')
add('P1(i)','T_d ~ Poisson(Lambda_d): |mean(T)-Lambda_d| and |var(T)-Lambda_d|',len(T),float(max(abs(T.mean()-8.0),abs(T.var()-8.0))))

# ---------- P2: within-district scale invariance (sum-preserving softmax) ----------
c=np.exp(rng.normal(0,2,ND)); alloc2=allocate(lam*c[DIST],np.ones(N,bool),tot=Tc)
add('P2','allocation invariant to per-district rescaling of lambda: max abs change',N,float(np.max(abs(alloc2-alloc))))
eta=np.log(lam); sm=np.exp(eta-np.array([eta[DIST==k].max() if (DIST==k).any() else 0 for k in range(ND)])[DIST])
sm=sm/np.bincount(DIST,weights=sm,minlength=ND)[DIST]*Tc[DIST]
add('P2','allocation equals T_d * softmax of log-intensity within district: max abs difference',N,float(np.max(abs(sm-alloc))))

# ---------- P3: gradient identities (autograd vs closed form) ----------
a=torch.tensor(np.log(pi/(1-pi)),requires_grad=True); b=torch.tensor(np.log(mu),requires_grad=True)
Tt=torch.tensor(Tc); Kt=torch.tensor(Kd); g=torch.tensor(np.where(d)[0])
B=torch.zeros(ND,N,dtype=torch.float64); B[torch.tensor(DIST),torch.arange(N)]=1.0
p_=torch.sigmoid(a); l_=p_*torch.exp(b); Lam=B@l_; Pi=B@p_
ZT=Tt[g].sum(); ZK=Kt[g].sum()
LT=((Lam-Tt*torch.log(Lam))[g]).sum()/ZT; LK=((Pi-Kt*torch.log(Pi))[g]).sum()/ZK
gaT,gbT=torch.autograd.grad(LT,[a,b],retain_graph=True); gaK,=torch.autograd.grad(LK,[a])
inD=torch.tensor(np.isin(DIST,np.where(d)[0]).astype(float))
yhat=torch.tensor(allocate(lam,np.ones(N,bool),tot=Tc))
cb=inD*(l_-yhat)/ZT; ca=inD*(1-p_)*(l_-yhat)/ZT; ck=inD*p_*(1-p_)*(1-(Kt/Pi)[torch.tensor(DIST)])/ZK
add('P3(i)','dL_T/dlog(mu_i) = (lambda_i - yhat_i)/Z_T: max abs error',N,float((gbT-cb).abs().max()))
add('P3(ii)','dL_T/da_i = (1-pi_i)(lambda_i - yhat_i)/Z_T: max abs error',N,float((gaT-ca).abs().max()))
add('P3(iii)','dL_K/da_i = pi_i(1-pi_i)(1-K_d/Pi_d)/Z_K: max abs error',N,float((gaK-ck).abs().max()))
grd=torch.tensor(np.bincount(DIST,weights=gbT.detach().numpy(),minlength=ND));
add('P3(iv)','district sum of dL_T/dlog(mu_i) = (Lambda_d - T_d)/Z_T: max abs error',ND,float(((grd-(Lam-Tt)/ZT)[g]).abs().max()))

# ---------- P4: non-identifiability of the two-part split ----------
def loss_np(pp,mm):
    lam_=pp*mm; L=np.bincount(DIST,weights=lam_,minlength=ND); Pp=np.bincount(DIST,weights=pp,minlength=ND); gg=np.where(d)[0]
    return ((L-Tc*np.log(L))[gg]).sum()/Tc[gg].sum()+((Pp-Kd*np.log(Pp))[gg]).sum()/Kd[gg].sum()
base=loss_np(pi,mu); pi2=pi.copy(); mu2=mu.copy(); moved=0
for k in np.where(d)[0]:
    w=np.where(DIST==k)[0]
    if len(w)<2: continue
    pi2[w]=pi[w].sum()/len(w); mu2[w]=lam[w]/pi2[w]; moved+=1   # equal coverage within district; lambda_i and Pi_d unchanged
add('P4','loss change after re-splitting (pi, mu) with lambda_i and Pi_d fixed (max abs)',moved,float(abs(loss_np(pi2,mu2)-base)))
ad=W.new_admin.fillna(0).values; ev=np.where(L.EVAL&np.isin(DIST,np.where(d)[0]))[0]
add('P4','Spearman(mu, admin records): fitted split / alternative split with identical loss',len(ev),float(spearmanr(mu[ev],ad[ev])[0]),f'alternative = {spearmanr(mu2[ev],ad[ev])[0]:.3f}')
# ---------- P5: unbiased quasi-score for the coverage counts ----------
S=[]; Ksim_var=[]
for r in range(4000):
    Ks=np.bincount(DIST,weights=(rng.random(N)<pi).astype(float),minlength=ND)
    Pp=np.bincount(DIST,weights=pi,minlength=ND); S.append(((1-Ks/Pp))[np.where(d)[0]]); Ksim_var.append(Ks)
S=np.array(S); m=S.mean(0); sd=S.std(0); ok=sd>1e-12; se=sd[ok]/np.sqrt(len(S))
add('P5(i)','E[1 - K_d/Pi_d] = 0 at the generating pi: max |mean|/s.e. over districts with random K_d',int(ok.sum()),float(np.max(abs(m[ok])/se)),'4,000 simulated coverage draws')
Ksim_var=np.array(Ksim_var); Pp=np.bincount(DIST,weights=pi,minlength=ND); vb=np.bincount(DIST,weights=pi*(1-pi),minlength=ND); pos=vb>1e-6
add('P5(ii)','simulated Var(K_d) vs sum_i pi_i(1-pi_i): median relative error',int(pos.sum()),float(np.median(abs(Ksim_var.var(0)[pos]-vb[pos])/vb[pos])))
add('P5(ii)','median ratio Var(K_d)/Pi_d = sum pi(1-pi)/sum pi (<= 1)',int((Pp>0).sum()),float(np.median(vb[Pp>0]/Pp[Pp>0])))
# ---------- P6: locality of message passing ----------
import scipy.sparse as sp
Adj=sp.coo_matrix((np.ones(L._ei.shape[1]),(L._ei[0],L._ei[1])),shape=(N,N)).tocsr()
R2=((Adj+sp.eye(N))@(Adj+sp.eye(N))).tocsr()
add('P6','mean size of 2-hop receptive field (wards)',N,float(np.diff(R2.indptr).mean()))
# perturb features outside the 2-hop field of a ward and check its intensity is unchanged (model in eval mode)
torch.set_default_dtype(torch.float32)
net=Net(X.shape[1],kind='gnn',k_out=2); net.eval()
i0=int(np.argmax(np.diff(R2.indptr))); far=np.setdiff1d(np.arange(N),R2[i0].indices)
Xp=X.copy(); Xp[far]+=np.random.default_rng(3).normal(0,5,(len(far),X.shape[1])).astype(np.float32)
with torch.no_grad():
    o1=net(torch.tensor(X),P,M)[i0]; o2=net(torch.tensor(Xp),P,M)[i0]
add('P6','output change at a ward when only wards outside its 2-hop field change',len(far),float((o1-o2).abs().max()))
add('C(ost)','wall-clock seconds to train one two-part model (one fold, CPU)',1,float(t_fit))
pd.DataFrame(rows).to_csv(ROOT+'/outputs/17_theory_checks.csv',index=False)
print(pd.DataFrame(rows).to_string())
