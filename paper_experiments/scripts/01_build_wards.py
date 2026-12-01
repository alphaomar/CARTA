"""Build the ward table for the downscaling study.
Unit: 3,663 GADM 4.1 mainland wards (2012 vintage).
SBR 2024 establishment counts (aggregated on the user's Mac, by SBR ward name) are linked to GADM wards via
 (a) SPARK_ward_crosswalk_v3 (direct name matches), then
 (b) SPARK_sbr_unmatched_to_2022_matches (post-2012 wards -> 2022 PHC ward -> dominant 2012 parent ward).
Zanzibar and non-geographic SBR units cannot be linked (GADM ward layer is mainland only) and are reported.
Outputs: outputs/wards.csv (features + labels), outputs/edges.csv, outputs/linkage_report.json
"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import pandas as pd, numpy as np, json, os
D=ROOT+'/data'; O=ROOT+'/outputs'; os.makedirs(O,exist_ok=True)
k=['region_norm','district_norm','ward_norm']
a=pd.read_csv(f'{D}/sbr2024_counts_by_sbr_ward.csv')
if os.path.exists(f'{D}/sbr2024_registration_by_sbr_ward.csv'):
    a=a.merge(pd.read_csv(f'{D}/sbr2024_registration_by_sbr_ward.csv'),on=['region_norm','district_norm','ward_norm'],how='left')
cw=pd.read_csv(f'{D}/SPARK_ward_crosswalk_v3.csv')
um=pd.read_csv(f'{D}/SPARK_sbr_unmatched_to_2022_matches.csv')
um=um[um.accept.eq('accept')][k+['parent_gid_3','parent_share','tier']]
m=a.merge(cw[k+['gadm_gid_3','match_type']],on=k,how='left').merge(um,on=k,how='left')
m['gid_3']=m.gadm_gid_3.fillna(m.parent_gid_3)
m['link']=np.where(m.gadm_gid_3.notna(),'direct',np.where(m.parent_gid_3.notna(),'via_2022_parent','unlinked'))
ZNZ={'kaskazini unguja','kusini unguja','mjini magharibi','kaskazini pemba','kusini pemba'}
m['zanzibar']=m.region_norm.isin(ZNZ)
rep={'establishments_total':int(m.n.sum()),
     'share_direct':float(m.loc[m.link=='direct','n'].sum()/m.n.sum()),
     'share_via_2022_parent':float(m.loc[m.link=='via_2022_parent','n'].sum()/m.n.sum()),
     'share_unlinked_zanzibar':float(m.loc[(m.link=='unlinked')&m.zanzibar,'n'].sum()/m.n.sum()),
     'share_unlinked_mainland':float(m.loc[(m.link=='unlinked')&~m.zanzibar,'n'].sum()/m.n.sum()),
     'top_unlinked_mainland':m[(m.link=='unlinked')&~m.zanzibar].nlargest(12,'n')[k+['n']].to_dict('records')}
mainland_n=m.loc[~m.zanzibar,'n'].sum()
rep['mainland_linked_share']=float(m.loc[(~m.zanzibar)&(m.link!='unlinked'),'n'].sum()/mainland_n)
# district-level linkage quality (by SBR district name, mainland)
mm=m[~m.zanzibar]
dq=mm.groupby(['region_norm','district_norm']).apply(lambda g:pd.Series({'n':g.n.sum(),'linked':g.loc[g.link!='unlinked','n'].sum()}),include_groups=False)
dq['share']=dq.linked/dq.n
rep['sbr_districts_mainland']=int(len(dq)); rep['sbr_districts_linked_ge_0.95']=int((dq.share>=.95).sum())
cnt=[c for c in a.columns if c not in k]
# GADM-district linkage quality: map each SBR district to the GADM district holding most of its linked
# establishments, attribute its unlinked establishments there, and compute linked share per GADM district.
gid2=m[m.link!='unlinked'].assign(gid_2=lambda d:d.gid_3.str.rsplit('.',n=1).str[0]+'_1')
dmap=gid2.groupby(['region_norm','district_norm','gid_2']).n.sum().reset_index().sort_values('n').drop_duplicates(['region_norm','district_norm'],keep='last')
mm2=m[~m.zanzibar].merge(dmap[['region_norm','district_norm','gid_2']],on=['region_norm','district_norm'],how='left')
q=mm2.groupby('gid_2').apply(lambda g:pd.Series({'n_attr':g.n.sum(),'n_linked':g.loc[g.link!='unlinked','n'].sum()}),include_groups=False)
q['linked_share']=q.n_linked/q.n_attr
q.to_csv(f'{O}/district_linkage_quality.csv')
rep['gadm_districts_linked_ge_0.95']=int((q.linked_share>=.95).sum()); rep['gadm_districts_with_sbr']=int(len(q))
y=m[m.link!='unlinked'].groupby('gid_3')[cnt].sum()

# ---- features (all from satellite products, no SBR information) ----
v=pd.read_csv(f'{D}/A1_ward_viirs_2012_2024_all.csv.gz')
b=pd.read_csv(f'{D}/A2_ward_openbuildings_2016_2023_all.csv.gz')
g=pd.read_csv(f'{D}/A3_ward_ghsl_1975_2020_all.csv.gz')
w=pd.read_csv(f'{D}/A4_ward_wsf_evo_1985_2015_all.csv.gz')
at=pd.read_csv(f'{D}/SPARK_ward_attributes.csv').set_index('GID_3')
base=v[v.year==2023][['GID_1','NAME_1','GID_2','NAME_2','GID_3','NAME_3']].set_index('GID_3')
def pv(df,col,yr): return df[df.year==yr].set_index('GID_3')[col]
F=pd.DataFrame(index=base.index)
F['viirs23']=pv(v,'rad_masked',2023); F['viirs13']=pv(v,'rad_masked',2013); F['litpix23']=pv(v,'lit_pix',2023)
F['npix']=pv(v,'npix',2023)
for t in ['bld_t30','bld_t50','bld_t70']: F[t+'_23']=pv(b,t,2023)
F['bld_t50_16']=pv(b,'bld_t50',2016)
F['ghsl20']=pv(g,'built_surface',2020); F['ghsl00']=pv(g,'built_surface',2000); F['ghsl20_nres']=pv(g,'built_surface_nres',2020)
ws=w.set_index('GID_3'); F['wsf15']=ws.wsf_2015; F['wsf00']=ws.wsf_2000
F['area_km2']=at.area_km2; F['deg']=at.deg_contig; F['cx']=at.cx; F['cy']=at.cy
F=F.fillna(0)
# derived (log, growth, density)
for c in ['viirs23','viirs13','litpix23','bld_t30_23','bld_t50_23','bld_t70_23','bld_t50_16','ghsl20','ghsl00','ghsl20_nres','wsf15','wsf00','area_km2']:
    F['log_'+c]=np.log1p(F[c].clip(lower=0))
F['g_viirs']=F.log_viirs23-F.log_viirs13; F['g_bld']=F.log_bld_t50_23-F.log_bld_t50_16
F['g_ghsl']=F.log_ghsl20-F.log_ghsl00; F['g_wsf']=F.log_wsf15-F.log_wsf00
F['dens_bld']=F.bld_t50_23/(F.area_km2+1e-3); F['log_dens_bld']=np.log1p(F.dens_bld)
W=base.join(F).join(y).fillna({c:0 for c in cnt})
W['label_observed']=W.index.isin(y.index)
W.to_csv(f'{O}/wards.csv')
e=pd.read_csv(f'{D}/SPARK_edges_E1_contiguity.csv'); e=e[e.a.isin(W.index)&e.b.isin(W.index)]
e.to_csv(f'{O}/edges.csv',index=False)
rep.update({'gadm_wards':int(len(W)),'wards_with_label':int(W.label_observed.sum()),'edges':int(len(e)),
            'gadm_districts':int(W.GID_2.nunique()),'linked_establishments':int(W.n.sum())})
json.dump(rep,open(f'{O}/linkage_report.json','w'),indent=1,default=str)
print(json.dumps({x:rep[x] for x in rep if x!='top_unlinked_mainland'},indent=1)); print(rep['top_unlinked_mainland'][:8])
