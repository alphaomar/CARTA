"""Round-4 recent baselines (see revision4/triage.md). usage: SEED=8000 python3 r4_train.py <preset>
  recent    CARTA (sanity), GPS (linear attention), SGFormer, NAGphormer, PE-GNN, instance-level loss, EasyLLP; 5 seeds
  gpsfull   GPS with full softmax attention, 1 seed (cost check)"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, "prepare_data.py")): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get("CARTA_ROOT", _find_root())  # repository root; set CARTA_ROOT to override
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r4lib as Q
OUT = ROOT + '/revision4/outputs'; os.makedirs(OUT, exist_ok=True)
SEED = int(os.environ.get('SEED', '8000')); p = sys.argv[1]; t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
if p == 'recent':
    C = {'carta_S2': dict(enc='carta'), 'gps_S2': dict(enc='gpslin'), 'sgformer_S2': dict(enc='sgformer'),
         'nagphormer_S2': dict(enc='nagphormer'), 'pegnn_S2': dict(enc='pegnn'),
         'instance_S2': dict(enc='carta', loss_kind='instance'), 'easyllp_S2': dict(enc='carta', loss_kind='easyllp')}
    Q.run(C, 5, SEED, log=log).to_csv(f'{OUT}/r4_recent_preds.csv')
elif p == 'gpsfull':
    Q.run({'gpsfull_S2': dict(enc='gps')}, 1, SEED, log=log).to_csv(f'{OUT}/r4_gpsfull_preds.csv')
log('done')
