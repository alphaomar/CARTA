"""[attention extension] What does the attention attend to? Trains one two-part S2 model of the given kind on
fold 0 (seed 8000), runs it on all wards, and summarises the attention weights of every attention layer:
 - neighbour attention (gatv2 / attsage / transconv): for each receiving ward with >=2 neighbours, the attention
   weight relative to uniform (alpha_ij * n_i) on neighbours that the census enumerated vs did not, and the Spearman
   correlation between alpha_ij*n_i and the neighbour's log night-time light; heads averaged.
 - district attention (sage_datt): the same, over wards of the same district (self included).
Enumeration is used only to describe the weights, never in training. usage: attention_diag.py KIND
Writes revision/outputs/attention_diag_<KIND>.csv"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, os, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
kind=sys.argv[1]; sys.argv=['x','none']
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'train_variants.py')).read().split("preset=sys.argv[1]")[0]
exec(src)
tr,te=FOLDS[0]; d=np.zeros(ND,bool); d[tr]=True
fit(d,8000,kind=kind,two_part=True,use_K=True); net=fit.last_net
with torch.no_grad(): net()
lit=np.log1p(W.viirs23.clip(lower=0).values)
mods=[(n,m) for n,m in net.named_modules() if getattr(m,'last_alpha',None) is not None]
rows=[]
for name,m in mods:
    al=m.last_alpha.mean(1).numpy(); s_=m.src.numpy(); t_=m.dst.numpy()
    keep=s_!=t_ if 'datt' not in name else np.ones(len(s_),bool)
    deg=np.bincount(t_[keep],minlength=N); rel=al[keep]*deg[t_[keep]]; ss=s_[keep]; tt=t_[keep]; ok=deg[tt]>=2
    for scope,mask in [('all receivers',ok),('receivers in test districts',ok&np.isin(DIST[tt],te))]:
        e1=enum[ss[mask]]==1
        rows.append(dict(kind=kind,layer=name,scope=scope,n_edges=int(mask.sum()),
            rel_att_enumerated_nbr=rel[mask][e1].mean(),rel_att_unenumerated_nbr=rel[mask][~e1].mean(),
            spearman_relatt_vs_nbr_loglight=spearmanr(rel[mask],lit[ss[mask]])[0],
            mean_max_weight=pd.Series(al[keep][mask]).groupby(tt[mask]).max().mean()))
R=pd.DataFrame(rows); R.to_csv(f'{ROOT}/revision/outputs/attention_diag_{kind}.csv',index=False); print(R.round(3).to_string())
