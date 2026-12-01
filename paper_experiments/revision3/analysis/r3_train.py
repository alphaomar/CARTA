"""Round-3 experiments. usage: SEED=8000 python3 r3_train.py <preset>
Presets (pre-specified in revision3/triage.md before running):
  baseline   CARTA-S2 and CARTA-S1 re-trained (5 seeds) to reproduce Table 3 with the current environment
  linear     two-part log-linear model on [X, AX, A^2X], S1 and S2 (R3.2), 5 seeds
  supervised CARTA two-part network trained on ward labels of training regions (R3.6), 5 seeds
  knoise     CARTA-S2 with noisy / under-counted training K_d (R3.1), 5 seeds
  robust     CARTA-S1 and S2 under reduced supervision, noisy totals, removed satellite layers, region totals (R3.3), 3 seeds
  partition  CARTA-S2, CARTA-S1, CARTA-1P and the two-part linear S2 on two new region-to-fold partitions (R3.4), 3 seeds
  linkage    CARTA-S2, CARTA-S1 with linkage thresholds 0.90 and 0.80 (R3.8), 3 seeds
Writes revision3/outputs/r3_<preset>[_p<k>|_thr<t>]_preds.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3lib as R
SEED = int(os.environ.get('SEED', '8000')); OUT = ROOT+'/revision3/outputs'; os.makedirs(OUT, exist_ok=True)
S2 = dict(two_part=True, use_K=True, offset='K'); S1 = dict(two_part=True, use_K=False, offset='T'); P1 = dict(two_part=False)
p = sys.argv[1]; t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
def save(df, tag): df.to_csv(f'{OUT}/r3_{tag}_preds.csv'); log(f'wrote r3_{tag}_preds.csv')
if p == 'baseline':
    save(R.run({'carta_S2': S2, 'carta_S1': S1}, 5, SEED, log=log), p)
elif p == 'linear':
    save(R.run({'linlag_S2': dict(kind='linlag', **S2), 'linlag_S1': dict(kind='linlag', **S1)}, 5, SEED, log=log), p)
elif p == 'supervised':
    save(R.run({'carta_sup': dict(supervised=True, **S2)}, 5, SEED, log=log), p)
elif p == 'knoise':
    save(R.run({'carta_S2_knoise0.1': dict(k_noise=0.1, **S2), 'carta_S2_knoise0.3': dict(k_noise=0.3, **S2),
                'carta_S2_kscale0.8': dict(k_scale=0.8, **S2)}, 5, SEED, log=log), p)
elif p == 'robust':
    C = {}
    for nm, base in (('S2', S2), ('S1', S1)):
        C[f'carta_{nm}_frac0.5'] = dict(train_frac=0.5, **base); C[f'carta_{nm}_frac0.25'] = dict(train_frac=0.25, **base)
        C[f'carta_{nm}_region'] = dict(group='region', **base)
        for s in (0.1, 0.3, 0.5): C[f'carta_{nm}_tnoise{s}'] = dict(t_noise=s, **base)
        C[f'carta_{nm}_nolights'] = dict(drop=['log_viirs', 'log_litpix', 'g_viirs'], **base)
        C[f'carta_{nm}_nobld'] = dict(drop=['log_bld', 'g_bld', 'log_dens_bld'], **base)
        C[f'carta_{nm}_noghslwsf'] = dict(drop=['log_ghsl', 'log_wsf', 'g_ghsl', 'g_wsf'], **base)
    save(R.run(C, 3, SEED, log=log), p)
elif p == 'partition':
    for k in (1, 2):
        save(R.run({'carta_S2': S2, 'carta_S1': S1, 'carta_1P': P1, 'linlag_S2': dict(kind='linlag', **S2)}, 3, SEED, partition=k, log=log), f'{p}_p{k}')
elif p == 'linkage':
    for thr in (0.90, 0.80):
        save(R.run({'carta_S2': dict(thr=thr, **S2), 'carta_S1': dict(thr=thr, **S1)}, 3, SEED, log=log), f'{p}_thr{thr:.2f}')
log('done')
