"""Round-4 evaluation of the recent baselines (setting S2). Same metrics and region-block bootstrap as r3_eval.py;
paired differences against CARTA-S2 and against the rule. Writes revision4/outputs/r4_eval_recent.csv."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, "prepare_data.py")): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get("CARTA_ROOT", _find_root())  # repository root; set CARTA_ROOT to override
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = [sys.argv[0], 'none']
import r3lib as R
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r3_eval.py')).read().split("task = sys.argv[1]")[0]
exec(compile(src, 'r3_eval.py', 'exec'))
O4 = f'{ROOT}/revision4/outputs'
D = pd.read_csv(f'{O4}/r4_recent_preds.csv', index_col=0)
ev, _ = R.masks(0.95); ev = np.where(ev)[0]; S = Scorer(D, ev)
names = ['carta_S2', 'gps_S2', 'sgformer_S2', 'nagphormer_S2', 'pegnn_S2', 'instance_S2', 'easyllp_S2']
M = {'rule': rule(D)}; M.update({m: model(D, m) for m in names})
out = S.table(M, refs=('rule', 'carta_S2'))
if os.path.exists(f'{O4}/r4_gpsfull_preds.csv'):
    G = pd.read_csv(f'{O4}/r4_gpsfull_preds.csv', index_col=0)
    g = dict(model='gpsfull_S2_1seed', **dict(zip(COLS, S.stats(model(G, 'gpsfull_S2'), ev))))
    g.update({f'{c}_carta_S2_seed0': v for c, v in zip(COLS, S.stats(model(D, 'carta_S2', [0]), ev))})
    out = pd.concat([out, pd.DataFrame([g])])
out.to_csv(f'{O4}/r4_eval_recent.csv', index=False)
print(out[['model'] + COLS].round(3).to_string())
