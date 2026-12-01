"""Split-conformal intervals for downscaled ward counts.
Scenario: ward labels are available for a small random set of calibration districts (10% of scoring districts);
intervals are scored on the remaining scoring districts. 500 random calibration draws (seed 5050).
Score: |y - p| / sqrt(p + 1). Mondrian variant: separate quantiles by predicted-count tercile.
usage: python3 06_conformal.py <predictions csv> <column prefix> [alpha]"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
sys.path.insert(0,ROOT+'/scripts'); from lib_ds import y, DIST, EVAL, W, O
f,prefix=sys.argv[1],sys.argv[2]; alpha=float(sys.argv[3]) if len(sys.argv)>3 else 0.1
P=pd.read_csv(f,index_col=0); cols=[c for c in P.columns if c.startswith(prefix)]
p=P[cols].mean(1).values  # seed ensemble (allocations sum to district totals)
ev=np.where(EVAL)[0]; dists=np.unique(DIST[ev]); rng=np.random.default_rng(5050)
sc=np.abs(y-p)/np.sqrt(p+1)
terc=np.digitize(p,np.quantile(p[ev],[1/3,2/3]))
def qhat(s): n=len(s); return np.quantile(s,min(1,np.ceil((n+1)*(1-alpha))/n))
rows=[]
for b in range(500):
    cal_d=rng.choice(dists,max(3,int(0.1*len(dists))),replace=False)
    cal=ev[np.isin(DIST[ev],cal_d)]; tst=ev[~np.isin(DIST[ev],cal_d)]
    qs=qhat(sc[cal]); lo=np.clip(p-qs*np.sqrt(p+1),0,None); hi=p+qs*np.sqrt(p+1)
    qm=np.array([qhat(sc[cal][terc[cal]==k]) if (terc[cal]==k).sum()>5 else qs for k in range(3)])
    lom=np.clip(p-qm[terc]*np.sqrt(p+1),0,None); him=p+qm[terc]*np.sqrt(p+1)
    cov=(y>=lo)&(y<=hi); covm=(y>=lom)&(y<=him)
    r=dict(draw=b,n_cal=len(cal),cov=cov[tst].mean(),width=(hi-lo)[tst].mean(),cov_mond=covm[tst].mean(),width_mond=(him-lom)[tst].mean())
    for k,nm in enumerate(['low','mid','high']):
        r[f'cov_{nm}']=cov[tst][terc[tst]==k].mean(); r[f'cov_mond_{nm}']=covm[tst][terc[tst]==k].mean()
    rows.append(r)
R=pd.DataFrame(rows); out=f'{O}/06_conformal_{prefix.rstrip("_")}.csv'; R.to_csv(out,index=False)
S=R.drop(columns='draw').agg(['mean','std']).T; S['p05']=R.drop(columns='draw').quantile(.05); S['p95']=R.drop(columns='draw').quantile(.95)
print(S.round(3).to_string())
