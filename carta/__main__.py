"""Command line.

  python -m carta demo                 run CARTA-S2, CARTA-S1 and the rule on a simulated register (no data needed)
  python -m carta reproduce            reproduce Table 3 of the paper (needs the licensed NBS files in data/nbs)
  python -m carta predict --setting S2 --out predictions.csv
                                       train on all reliable districts and write ward estimates
"""
from __future__ import annotations
import argparse, sys, time
import numpy as np
import pandas as pd
from . import make_synthetic, load_tanzania, Config, cross_validate, scores, as_prediction, rule_prediction, fit, allocate


def _table(data, preds):
    rows = [dict(model=k, **scores(data, **v)) for k, v in preds.items()]
    return pd.DataFrame(rows).set_index('model').round(3)


def demo(args):
    data = make_synthetic(seed=args.seed)
    print(f'Simulated register: {data.n} wards, {data.n_districts} districts, {data.n_regions} regions, '
          f'{int(data.enumerated.sum())} enumerated wards')
    preds = {'rule': rule_prediction(data)}
    for s in ('S1', 'S2'):
        t = time.time(); preds[f'CARTA-{s}'] = as_prediction(cross_validate(data, Config(setting=s), seeds=tuple(range(args.seeds))))
        print(f'CARTA-{s} trained in {time.time() - t:.0f} s')
    print(_table(data, preds).to_string())


def reproduce(args):
    data = load_tanzania(args.data)
    if data.y is None: sys.exit('Licensed NBS files not found in data/nbs (see data/nbs/README.md).')
    preds = {'rule': rule_prediction(data)}
    for s in ('1P', 'S1', 'S2'):
        print(f'training CARTA-{s} (5 seeds x 5 folds) ...', flush=True)
        preds[f'CARTA-{s}'] = as_prediction(cross_validate(data, Config(setting=s), verbose=True))
    t = _table(data, preds); print(t.to_string())
    print('\nPaper, Table 3: rule 0.701 / 34.56 / 0.644; CARTA-S1 0.782 / 30.59 / 0.741; CARTA-S2 0.928 / 29.24 / 0.868 '
          '(coverage AUC / MAE / gap AUC)')


def predict(args):
    data = load_tanzania(args.data)
    if data.y is None: sys.exit('Training needs district totals: add the NBS files to data/nbs.')
    cfg = Config(setting=args.setting); lam = np.zeros(data.n); pi = np.zeros(data.n)
    for s in range(args.seeds):
        p, m, l = fit(data, np.ones(data.n_districts, bool), 8000 + s, cfg); lam += l / args.seeds; pi += np.nan_to_num(p) / args.seeds
    out = pd.DataFrame({'GID_3': data.ids, 'coverage_prob': pi if cfg.two_part else np.nan, 'expected_records': lam,
                        'allocated_records': allocate(lam, data.district, data.totals())})
    out.to_csv(args.out, index=False); print(f'wrote {args.out}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='carta', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('demo'); d.add_argument('--seed', type=int, default=0); d.add_argument('--seeds', type=int, default=3); d.set_defaults(f=demo)
    r = sp.add_parser('reproduce'); r.add_argument('--data', default='data'); r.set_defaults(f=reproduce)
    p = sp.add_parser('predict'); p.add_argument('--data', default='data'); p.add_argument('--setting', default='S2', choices=['S1', 'S2', '1P'])
    p.add_argument('--seeds', type=int, default=5); p.add_argument('--out', default='carta_predictions.csv'); p.set_defaults(f=predict)
    a = ap.parse_args(argv); a.f(a)


if __name__ == '__main__':
    main()
