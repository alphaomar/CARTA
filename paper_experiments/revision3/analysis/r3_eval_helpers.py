"""Shared loader: ensembled allocations of rule, CARTA-1P, CARTA-S1, CARTA-S2 on the paper's partition."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import re, pandas as pd
O = ROOT+'/revision3/outputs'; RO = ROOT+'/revision/outputs'
def _ens(D, m, k): return D[[c for c in D.columns if re.fullmatch(re.escape(m) + r'_s\d+_' + k, c)]].mean(1).values
def load_models():
    B = pd.read_csv(f'{O}/r3_baseline_preds.csv', index_col=0); Bb = pd.read_csv(f'{RO}/tv_backbones_preds.csv', index_col=0)
    return {'rule': B.rule_alloc.values, 'carta_1P': _ens(Bb, 'onepart_sage', 'lam'), 'carta_S1': _ens(B, 'carta_S1', 'lam'),
            'carta_S2': _ens(B, 'carta_S2', 'lam')}, B
