"""Assemble the pipeline inputs from the public data in this repository and the licensed NBS files.

Public (in this repository):
  data/ward_features.csv   3,663 mainland and Zanzibar wards (GADM 4.1 level-3 IDs): satellite and settlement features
  data/ward_edges.csv      ward contiguity graph (pairs of GADM IDs)
Licensed (NOT in this repository; build them from the NBS SBR 2023/24 microdata, see data/nbs/README.md):
  data/nbs/ward_register_counts.csv       one row per ward (GID_3) with register counts
  data/nbs/district_linkage_quality.csv   one row per district (gid_2) with the share of records linked to wards
Writes paper_experiments/outputs/wards.csv, outputs/edges.csv and outputs/district_linkage_quality.csv, the files every script reads.
usage: python3 prepare_data.py
"""
import os, sys, pandas as pd
ROOT = os.environ.get('CARTA_ROOT', os.path.dirname(os.path.abspath(__file__)))   # paper_experiments/
REPO = os.path.dirname(ROOT)
D, NBS, O = f'{REPO}/data', f'{REPO}/data/nbs', f'{ROOT}/outputs'
COUNT_COLS = ['n', 'registered', 'licensed', 'workers', 'new_admin', 'entry_2019_23', 'entry_valid', 'sec_manuf', 'sec_trade',
              'sec_accom', 'sec_services', 'sec_public_social', 'sec_other', 'unregistered', 'registered_yes',
              'reg_not_applicable', 'reg_missing', 'label_observed']
need = [f'{NBS}/ward_register_counts.csv', f'{NBS}/district_linkage_quality.csv']
missing = [p for p in need if not os.path.exists(p)]
if missing:
    sys.exit('Missing licensed NBS files:\n  ' + '\n  '.join(missing) + '\nSee data/nbs/README.md for how to build them.')
F = pd.read_csv(f'{D}/ward_features.csv')
C = pd.read_csv(need[0])
bad = [c for c in ['GID_3'] + COUNT_COLS if c not in C.columns]
if bad: sys.exit(f'ward_register_counts.csv lacks columns: {bad}')
W = F.merge(C[['GID_3'] + COUNT_COLS], on='GID_3', how='left', validate='one_to_one')
for c in COUNT_COLS:
    W[c] = W[c].fillna(False) if c == 'label_observed' else W[c].fillna(0.0)
os.makedirs(O, exist_ok=True)
W.set_index('GID_3').to_csv(f'{O}/wards.csv')
pd.read_csv(f'{D}/ward_edges.csv').to_csv(f'{O}/edges.csv', index=False)
pd.read_csv(need[1]).to_csv(f'{O}/district_linkage_quality.csv', index=False)
print(f'wrote {O}/wards.csv ({len(W)} wards), edges.csv, district_linkage_quality.csv')
