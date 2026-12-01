"""[revision v3: Fig. 2 of scripts/10_figures.py redrawn at its printed width (16.8 cm) so that text is >= 7 pt; data unchanged]"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
"""Paper figures from saved outputs (no model fitting). Palette: validated default categorical slots 1-3."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, geopandas as gpd
from matplotlib.colors import LogNorm
O=ROOT+'/outputs'; F=ROOT+'/figures'; import os; os.makedirs(F,exist_ok=True)
BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a'; INK='#2b2b29'; MUTED='#6f6e69'; GRID='#e4e3df'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':8,'axes.edgecolor':MUTED,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
    'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6,'font.family':'DejaVu Sans'})
NAMES={'oracle_lgbm_supervised':'Upper bound: LightGBM on ward labels','agg_gnn':'GNN (contiguity)',
 'agg_gnn_hier_offset_multitask':'GNN + district ctx + offset + multi-task','agg_gnn_hier_multitask':'GNN + district ctx + multi-task',
 'agg_gnn_hier':'GNN + district ctx','agg_gnn_hier_offset':'GNN + district ctx + offset','agg_poisson_linear':'Poisson log-linear',
 'agg_mlp_offset_multitask':'MLP, no graph','rf_dasymetric':'RF dasymetric (WorldPop-style)'}

F=ROOT+'/revision/outputs'
# Fig 2: supervision scarcity / granularity
S=pd.read_csv(f'{O}/05_scarcity_granularity.csv'); M4=pd.read_csv(f'{O}/04_main_per_seed_all.csv')
order=[('Region\ntotals only','region_totals',1.0),('25% of\ndistricts','district_totals',0.25),('50% of\ndistricts','district_totals',0.5),('All\ndistricts',None,1.0)]
fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))
series=[('agg_poisson_linear','Poisson log-linear',ORANGE,'s'),('agg_gnn_hier','GNN + district ctx',AQUA,'^'),('agg_gnn_hier_multitask','GNN + district ctx + multi-task',BLUE,'o')]
for a,met,lab in zip(ax,['MAE','spearman'],['Ward MAE (lower is better)','Spearman (higher is better)']):
    for m,nm,c,mk in series:
        v=[]
        for _,st,fr in order:
            v.append(M4[M4.model==m][met].mean() if st is None else S[(S.setting==st)&(S.frac==fr)&(S.model==m)][met].mean())
        a.plot(range(4),v,marker=mk,color=c,lw=2,ms=6,mec='white',label=nm)
    rule_dist=M4[M4.model=='rule_sqrt_lights_x_bld'][met].mean(); rule_reg=S[(S.setting=='region_totals')&(S.model=='rule')][met].mean()
    a.plot([0],[rule_reg],'D',color=INK,ms=5); a.annotate('rule',(0,rule_reg),xytext=(6,0),textcoords='offset points',fontsize=8,color=INK,va='center'); a.axhline(rule_dist,color=INK,lw=1,ls='--')
    a.text(3.12,rule_dist,'rule',fontsize=8,color=INK,va='bottom')
    a.set_xticks(range(4)); a.set_xticklabels([o[0] for o in order]); a.set_ylabel(lab); a.set_xlim(-0.3,3.4)
ax[0].legend(frameon=False,fontsize=8,loc='upper right')
fig.tight_layout(); fig.savefig(f'{F}/fig2_supervision.pdf'); fig.savefig(f'{F}/fig2_supervision.png',dpi=200); plt.close(fig)
