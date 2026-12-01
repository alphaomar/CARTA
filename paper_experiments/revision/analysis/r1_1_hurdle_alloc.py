"""R1.1: allocation under the hurdle data model.
(i) Dispersion of held-out district totals under the fitted two-part S2 model.
(ii) Hurdle-variance best-linear-predictor (BLP) allocation vs proportional allocation on the census target.
(iii) Implementation check on simulated hurdle data with known truth.
Hurdle model: y_i = e_i z_i, e_i ~ Bern(pi_i), E z_i = mu_i, Var z_i = phi mu_i  =>  E y_i = pi_i mu_i = lambda_i,
Var y_i = v_i = pi_i mu_i (phi + (1 - pi_i) mu_i).  BLP of y_i given T_d: lambda_i + (v_i / V_d)(T_d - Lambda_d).
Inputs: outputs/12_two_part_preds.csv (test-fold pi, mu, allocated lambda per seed). Seeds: bootstrap 2026, simulation 1111.
Writes revision/outputs/r1_1_dispersion.csv, r1_1_blp_alloc.csv, r1_1_simulation.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import DIST, REG, EVAL, ND, O
OUT=ROOT+'/revision/outputs'
P=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0); m='twopart_gnn_S2'
yc=P.yc.values; en=P.enum.values; ev=np.where(EVAL)[0]
Tc=np.bincount(DIST,weights=yc,minlength=ND); dev=np.unique(DIST[ev])
seeds=sorted({int(c.split('_s')[1].split('_')[0]) for c in P.columns if c.startswith(m+'_s')})
pis=np.array([P[f'{m}_s{s}_pi'].values for s in seeds]); mus=np.array([P[f'{m}_s{s}_mu'].values for s in seeds])
props=np.array([P[f'{m}_s{s}_lam'].values for s in seeds])
def dsum(v): return np.bincount(DIST,weights=v,minlength=ND)
def blp(pi,mu,T,phi):
    lam=pi*mu; v=lam*(phi+(1-pi)*mu); Lam=dsum(lam); V=dsum(v)
    y=lam+v/np.maximum(V[DIST],1e-12)*(T[DIST]-Lam[DIST]); y=np.clip(y,0,None)
    s=dsum(y); return np.where(s[DIST]>0,y/np.maximum(s[DIST],1e-12)*T[DIST],0.0)
def prop(pi,mu,T):
    lam=pi*mu; Lam=dsum(lam); return lam/np.maximum(Lam[DIST],1e-12)*T[DIST]
# (i) dispersion, per seed then averaged, scoring districts only
rows=[]
for k,s in enumerate(seeds):
    lam=pis[k]*mus[k]; Lam=dsum(lam); V1=dsum(lam*(1+(1-pis[k])*mus[k]))
    r=(Tc-Lam)[dev]; rows.append(dict(seed=s,n_districts=len(dev),pearson_dispersion_poisson=np.mean(r**2/Lam[dev]),
        pearson_dispersion_hurdle_phi1=np.mean(r**2/V1[dev]),median_ratio_T_over_Lambda=np.median(Tc[dev]/Lam[dev])))
D=pd.DataFrame(rows); D.loc[len(D)]=dict(seed=-1,**D.drop(columns='seed').mean().to_dict()); D.to_csv(f'{OUT}/r1_1_dispersion.csv',index=False)
print(D.round(3).to_string())
# (ii) BLP vs proportional on the census target, seed-ensembled allocations
pos=pd.Series(en).groupby(DIST).transform('mean').values
def mae_set(yhat,idx):
    full=idx[pos[idx]>=0.9]; part=idx[pos[idx]<0.9]
    return np.array([np.mean(abs(yhat[idx]-yc[idx])),np.mean(abs(yhat[full]-yc[full])),np.mean(abs(yhat[part]-yc[part]))])
yp=props.mean(0); chk=np.max(abs(yp-np.mean([prop(pis[k],mus[k],Tc) for k in range(len(seeds))],0))[ev])
print('check: saved allocation = proportional allocation of pi*mu, max abs diff',chk)
rng=np.random.default_rng(2026); R=np.unique(REG[ev])
boots=[np.concatenate([ev[REG[ev]==r] for r in rng.choice(R,len(R))]) for _ in range(1000)]
base=mae_set(yp,ev); bb=np.array([mae_set(yp,i) for i in boots]); rows=[dict(allocation='proportional',MAE=base[0],MAE_full=base[1],MAE_part=base[2])]
for phi in (1.0,10.0,100.0):
    yb=np.mean([blp(pis[k],mus[k],Tc,phi) for k in range(len(seeds))],0)
    assert np.max(abs(dsum(yb)-Tc)[dev])<1e-6
    pt=mae_set(yb,ev); dd=np.array([mae_set(yb,i) for i in boots])-bb
    row=dict(allocation=f'hurdle_BLP_phi{phi:g}',MAE=pt[0],MAE_full=pt[1],MAE_part=pt[2])
    for j,c in enumerate(['MAE','MAE_full','MAE_part']): row['d_'+c]=f'{pt[j]-base[j]:+.2f} [{np.percentile(dd[:,j],2.5):+.2f}, {np.percentile(dd[:,j],97.5):+.2f}]'
    rows.append(row)
B=pd.DataFrame(rows); B.to_csv(f'{OUT}/r1_1_blp_alloc.csv',index=False); print(B.to_string())
# (iii) simulation with known truth (phi = 1, z ~ Poisson(mu)), ensembled pi and mu, scoring districts
pb=pis.mean(0); mb=mus.mean(0); rs=np.random.default_rng(1111); idx=ev; res=[]
for r in range(200):
    y=(rs.random(len(pb))<pb)*rs.poisson(mb); T=dsum(y)
    a=prop(pb,mb,T); b=blp(pb,mb,T,1.0)
    res.append([np.mean((a-y)[idx]**2),np.mean((b-y)[idx]**2),np.mean(abs(a-y)[idx]),np.mean(abs(b-y)[idx])])
res=np.array(res); S=pd.DataFrame([dict(replicates=200,mse_proportional=res[:,0].mean(),mse_blp=res[:,1].mean(),
    share_reps_blp_lower_mse=(res[:,1]<res[:,0]).mean(),mae_proportional=res[:,2].mean(),mae_blp=res[:,3].mean())])
S.to_csv(f'{OUT}/r1_1_simulation.csv',index=False); print(S.round(3).to_string())
