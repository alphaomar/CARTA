"""Fig. S1 with the round-3 model names (forest plot only)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, "prepare_data.py")): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get("CARTA_ROOT", _find_root())  # repository root; set CARTA_ROOT to override

import sys, re, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=ROOT+'/outputs'; F=ROOT+'/figures'
BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a'; INK='#2b2b29'; MUTED='#6f6e69'; GRID='#e4e3df'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':8.5,'axes.edgecolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6})
T=pd.read_csv(ROOT+'/revision/outputs/eval_v3.csv').set_index('model'); F=ROOT+'/revision/outputs'
NM={'rule':'Rule (lights × buildings)','onepart_gnn':'CARTA-1P','twopart_gnn_S1':'CARTA-S1','twopart_gnn_S2':'CARTA-S2','twopart_gnnhier_S2':'CARTA-S2 + district context'}
TASK=[('cov_AUC','Census coverage\n(AUC)'),('census_MAE','Register counts\n(MAE, lower is better)'),('gap_AUC_admin_in_unenumerated','Admin records in\nunenumerated wards (AUC)')]
def ci(s):
    m=re.findall(r'[-+]?\d*\.\d+',str(s)); return (float(m[1]),float(m[2])) if len(m)>=3 else (0,0)
fig,ax=plt.subplots(1,3,figsize=(6.69,3.0),sharey=True); yy=np.arange(len(NM))[::-1]
for a,(c,t) in zip(ax,TASK):
    base=T.loc['rule',c]
    for i,m in enumerate(NM):
        v=T.loc[m,c]
        if m=='rule': col=MUTED; lo=hi=v
        else:
            l,h=ci(T.loc[m,'d_'+c]); lo,hi=base+l,base+h; better=(h<0) if c=='census_MAE' else (l>0); worse=(l>0) if c=='census_MAE' else (h<0)
            col=BLUE if better else (ORANGE if worse else MUTED)
        a.plot([lo,hi],[yy[i]]*2,color=col,lw=2,solid_capstyle='round'); a.plot(v,yy[i],'o',ms=5,color=col,mec='white',mew=1)
        lab=f'{v:.2f}' if c!='census_MAE' else f'{v:.1f}'
        if m=='rule': a.annotate(lab,(v,yy[i]),xytext=(5,-3),textcoords='offset points',fontsize=8,color=INK,ha='left',va='top')
        else: a.text(hi,yy[i]+0.22,lab,fontsize=8,color=INK,ha='center')
    a.axvline(base,color=INK,lw=0.8,ls='--'); a.set_title(t,fontsize=8.5,color=INK); a.grid(axis='y',visible=False)
ax[0].set_yticks(yy); ax[0].set_yticklabels([NM[m] for m in NM])
fig.tight_layout(); fig.savefig(ROOT+'/paper/figs/fig5_two_part.pdf'); fig.savefig(ROOT+'/paper/figs/fig5_two_part.png',dpi=200); plt.close(fig)
# (map of panel b: see scripts/14_fig_two_part.py; needs the ward boundary file)
