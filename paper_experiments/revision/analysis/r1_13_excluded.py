"""R1.13: districts excluded from training and scoring (positive total and >=95% of records linked are required).
Counts by mainland/Zanzibar and compares included vs excluded wards on satellite features and linked register counts.
Writes revision/outputs/r1_13_excluded.csv and r1_13_excluded_features.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import sys, numpy as np, pandas as pd
sys.path.insert(0,ROOT+'/scripts'); import lib_ds as L
from lib_ds import W, DIST, ND, EVAL
OUT=ROOT+'/revision/outputs'
ok=L.DIST_OK[DIST]
reg=W['NAME_1'] if 'NAME_1' in W.columns else None
znz_names={'Kaskazini Pemba','Kaskazini Unguja','Kusini Pemba','Kusini Unguja','Mjini Magharibi'}
znz=reg.isin(znz_names).values if reg is not None else np.zeros(len(W),bool)
rows=[]
for lab,mask in [('included (scoring)',ok),('excluded: mainland',(~ok)&(~znz)),('excluded: Zanzibar',(~ok)&znz)]:
    rows.append(dict(group=lab,districts=len(np.unique(DIST[mask])),wards=int(mask.sum()),linked_records=float(W.n.fillna(0).values[mask].sum())))
E=pd.DataFrame(rows); E.to_csv(f'{OUT}/r1_13_excluded.csv',index=False); print(E.to_string())
feats=['viirs23','bld_t50_23','ghsl20','area_km2','n']
F=pd.DataFrame({lab:W.loc[mask,feats].median() for lab,mask in [('included',ok),('excluded_mainland',(~ok)&(~znz)),('excluded_zanzibar',(~ok)&znz)]})
F.to_csv(f'{OUT}/r1_13_excluded_features.csv'); print(F.round(3).to_string())
