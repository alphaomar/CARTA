"""[revision v3 of scripts/14_fig_two_part.py: reads revision/outputs/eval_v3.csv; figure drawn at its printed size (17 cm) with text >= 7 pt; rule labels moved off the reference line]
Fig 5: (a) the three tasks by model, with 95% region-bootstrap intervals for the difference vs the rule;
(b) map of one partly enumerated region: actual census enumeration vs predicted coverage (two-part S2), with
unenumerated wards holding administrative records marked."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, re, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, geopandas as gpd
O=ROOT+'/outputs'; F=ROOT+'/figures'
BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a'; INK='#2b2b29'; MUTED='#6f6e69'; GRID='#e4e3df'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':8.5,'axes.edgecolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6})
T=pd.read_csv(ROOT+'/revision/outputs/eval_v3.csv').set_index('model'); F=ROOT+'/revision/outputs'
NM={'rule':'Rule (lights × buildings)','onepart_gnn':'GNN, one part','twopart_gnn_S1':'CARTA, S1 (totals only)','twopart_gnn_S2':'CARTA, S2 (+ coverage counts)','twopart_gnnhier_S2':'CARTA + district ctx, S2'}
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
fig.text(0.99,0.005,'Interval = rule value + 95% region-bootstrap CI of the paired difference. Blue: better than rule; grey: n.s.; orange: worse.',ha='right',fontsize=7.5,color=MUTED)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(f'{F}/fig5_two_part.pdf'); fig.savefig(f'{F}/fig5_two_part.png',dpi=200); plt.close(fig)
reg=sys.argv[1] if len(sys.argv)>1 else 'Mwanza'
P=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0); W=pd.read_csv(f'{O}/wards.csv',index_col=0)
pi=P[[c for c in P.columns if c.startswith('twopart_gnn_S2_s') and c.endswith('_pi')]].mean(1)
G=gpd.read_file(ROOT+'/data/SPARK_wards_2012_GADM.gpkg').merge(pd.DataFrame({'enum':P.enum,'pi':pi,'admin':P.admin,'R':W.NAME_1}),left_on='GID_3',right_index=True)
g=G[G.R==reg]
fig,ax=plt.subplots(1,2,figsize=(5.6,2.8))
g.plot(column='enum',ax=ax[0],cmap='Blues',vmin=-0.3,vmax=1.2,edgecolor='white',linewidth=0.2); ax[0].set_title('Enumerated by SBR census (dark)',fontsize=8,color=INK)
g.plot(column='pi',ax=ax[1],cmap='Blues',vmin=0,vmax=1,edgecolor='white',linewidth=0.2,legend=True,legend_kwds={'label':'Predicted P(enumerated)','shrink':0.7})
ax[1].set_title('Two-part GNN (S2), from district counts',fontsize=9,color=INK)
gap=g[(g.enum==0)&(g.admin>0)]; pts=gap.representative_point()
for a in ax: pts.plot(ax=a,color=ORANGE,markersize=10,marker='^'); a.set_axis_off()
fig.text(0.5,0.02,'▲ wards not enumerated by the census but holding administrative (tax/industrial/employment) records',ha='center',fontsize=8,color=INK)
fig.savefig(f'{F}/fig6_coverage_{reg}.pdf',bbox_inches='tight'); fig.savefig(f'{F}/fig6_coverage_{reg}.png',dpi=200,bbox_inches='tight')
print('ok')
