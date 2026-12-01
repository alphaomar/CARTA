"""CARTA: Coverage-Aware Register Totals Allocation.

Graph neural allocation of district business register totals to wards, trained on aggregates only.

>>> from carta import make_synthetic, Config, cross_validate, scores, as_prediction
>>> data = make_synthetic(seed=0)
>>> out = cross_validate(data, Config(setting='S2'), seeds=(0,))
>>> scores(data, **as_prediction(out))['coverage_auc'] > 0.5
True
"""
from .data import WardData, load_tanzania, make_synthetic, FEATURES
from .model import CARTA
from .train import Config, fit, cross_validate, region_folds
from .allocate import allocate, allocate_truncated
from .evaluate import scores, paired_bootstrap, rule_prediction, as_prediction
from .conformal import intervals

__version__ = '1.0.0'
__all__ = ['WardData', 'load_tanzania', 'make_synthetic', 'FEATURES', 'CARTA', 'Config', 'fit', 'cross_validate',
           'region_folds', 'allocate', 'allocate_truncated', 'scores', 'paired_bootstrap', 'rule_prediction',
           'as_prediction', 'intervals']
