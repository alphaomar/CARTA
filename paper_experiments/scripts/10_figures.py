"""Paper figures from saved outputs (no model fitting). Palette: validated default categorical slots 1-3."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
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

# Fig 1: paired differences vs rule with region-bootstrap CIs
B=pd.read_csv(f'{O}/07_round2_ensemble_bootstrap.csv'); B=B[B.model!='rule_sqrt_lights_x_bld']
B=B.set_index('model').loc[[k for k in NAMES if k in B.model.values or k in B.index]]
fig,ax=plt.subplots(1,2,figsize=(7.0,3.0),sharey=True)
yy=np.arange(len(B))[::-1]
for a,(col,lab,better) in zip(ax,[('MAE','Δ MAE vs rule (lower is better)',-1),('spearman','Δ Spearman vs rule (higher is better)',1)]):
    d=B[f'd_{col}']; lo=B[f'd_{col}_lo']; hi=B[f'd_{col}_hi']
    sig=((lo>0)|(hi<0)); good=sig&(np.sign(d)==better)
    for i,(m,v) in enumerate(d.items()):
        c=BLUE if good[m] else (ORANGE if sig[m] else MUTED)
        a.plot([lo[m],hi[m]],[yy[i]]*2,color=c,lw=2,solid_capstyle='round'); a.plot(v,yy[i],'o',ms=5,color=c,mec='white',mew=1)
    a.axvline(0,color=INK,lw=0.8); a.set_xlabel(lab); a.grid(axis='y',visible=False)
ax[0].set_yticks(yy); ax[0].set_yticklabels([NAMES[m] for m in B.index])
fig.text(0.99,0.01,'Blue: significantly better; orange: significantly worse; grey: interval includes 0 (95% region bootstrap).',ha='right',fontsize=6.5,color=MUTED)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(f'{F}/fig1_effects.pdf'); fig.savefig(f'{F}/fig1_effects.png',dpi=200); plt.close(fig)

# Fig 2: supervision scarcity / granularity
S=pd.read_csv(f'{O}/05_scarcity_granularity.csv'); M4=pd.read_csv(f'{O}/04_main_per_seed_all.csv')
order=[('Region\ntotals only','region_totals',1.0),('25% of\ndistricts','district_totals',0.25),('50% of\ndistricts','district_totals',0.5),('All\ndistricts',None,1.0)]
fig,ax=plt.subplots(1,2,figsize=(7.0,2.8))
series=[('agg_poisson_linear','Poisson log-linear',ORANGE,'s'),('agg_gnn_hier','GNN + district ctx',AQUA,'^'),('agg_gnn_hier_multitask','GNN + district ctx + multi-task',BLUE,'o')]
for a,met,lab in zip(ax,['MAE','spearman'],['Ward MAE (lower is better)','Spearman (higher is better)']):
    for m,nm,c,mk in series:
        v=[]
        for _,st,fr in order:
            v.append(M4[M4.model==m][met].mean() if st is None else S[(S.setting==st)&(S.frac==fr)&(S.model==m)][met].mean())
        a.plot(range(4),v,marker=mk,color=c,lw=2,ms=6,mec='white',label=nm)
    rule_dist=M4[M4.model=='rule_sqrt_lights_x_bld'][met].mean(); rule_reg=S[(S.setting=='region_totals')&(S.model=='rule')][met].mean()
    a.plot([0],[rule_reg],'D',color=INK,ms=5); a.annotate('rule',(0,rule_reg),xytext=(6,0),textcoords='offset points',fontsize=7,color=INK,va='center'); a.axhline(rule_dist,color=INK,lw=1,ls='--')
    a.text(3.12,rule_dist,'rule',fontsize=7,color=INK,va='bottom')
    a.set_xticks(range(4)); a.set_xticklabels([o[0] for o in order]); a.set_ylabel(lab); a.set_xlim(-0.3,3.4)
ax[0].legend(frameon=False,fontsize=7,loc='upper right')
fig.tight_layout(); fig.savefig(f'{F}/fig2_supervision.pdf'); fig.savefig(f'{F}/fig2_supervision.png',dpi=200); plt.close(fig)

# Fig 3: conformal coverage by predicted-size tercile
fig,ax=plt.subplots(figsize=(4.2,2.6)); w=0.36; x=np.arange(4)
C=pd.read_csv(f'{O}/06_conformal_agg_gnn_s.csv')
plain=[C['cov'].mean(),C.cov_low.mean(),C.cov_mid.mean(),C.cov_high.mean()]; mond=[C.cov_mond.mean(),C.cov_mond_low.mean(),C.cov_mond_mid.mean(),C.cov_mond_high.mean()]
b1=ax.bar(x-w/2-0.01,plain,w,color=BLUE,label='Split conformal'); b2=ax.bar(x+w/2+0.01,mond,w,color=ORANGE,label='Mondrian by size tercile')
for b in list(b1)+list(b2): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.005,f'{b.get_height():.2f}',ha='center',fontsize=6.5,color=INK)
ax.axhline(0.9,color=INK,lw=1,ls='--'); ax.text(3.55,0.9,'nominal',fontsize=7,va='center')
ax.set_xticks(x); ax.set_xticklabels(['All wards','Small','Medium','Large']); ax.set_ylim(0.7,1.0); ax.set_xlim(-0.6,3.9); ax.set_ylabel('Coverage of 90% intervals')
ax.legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,1.18),ncol=2); ax.grid(axis='x',visible=False)
fig.tight_layout(); fig.savefig(f'{F}/fig3_conformal.pdf'); fig.savefig(f'{F}/fig3_conformal.png',dpi=200); plt.close(fig)

# Fig 4: map, one region: truth vs rule vs GNN (same log colour scale)
reg=sys.argv[1] if len(sys.argv)>1 else 'Mwanza'
G=gpd.read_file(ROOT+'/data/SPARK_wards_2012_GADM.gpkg')
P=pd.read_csv(f'{O}/04_main_preds_all.csv',index_col=0); Wd=pd.read_csv(f'{O}/wards.csv',index_col=0)
gn=P[[c for c in P.columns if c.startswith('agg_gnn_s')]].mean(1)
key='GID_3' if 'GID_3' in G.columns else G.columns[0]
G=G.merge(pd.DataFrame({'truth':Wd.n,'rule':P.rule_sqrt_lights_x_bld,'gnn':gn,'NAME_1x':Wd.NAME_1}),left_on=key,right_index=True)
g=G[G.NAME_1x==reg]
vmax=max(g.truth.max(),g.rule.max(),g.gnn.max()); norm=LogNorm(1,vmax)
fig,ax=plt.subplots(1,3,figsize=(7.0,2.8))
for a,col,t in zip(ax,['truth','rule','gnn'],['SBR 2024 (hidden truth)','Rule: lights × buildings','GNN from district totals']):
    g.plot(column=g[col].clip(lower=1),ax=a,cmap='Blues',norm=norm,edgecolor='white',linewidth=0.2); a.set_axis_off(); a.set_title(t,fontsize=8,color=INK)
sm=plt.cm.ScalarMappable(norm=norm,cmap='Blues'); cb=fig.colorbar(sm,ax=ax,fraction=0.025,pad=0.02); cb.set_label('Establishments per ward (log)')
fig.savefig(f'{F}/fig4_map_{reg}.pdf',bbox_inches='tight'); fig.savefig(f'{F}/fig4_map_{reg}.png',dpi=200,bbox_inches='tight'); plt.close(fig)
print('figures written to',F)
