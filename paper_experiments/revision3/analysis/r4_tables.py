"""Table and macros for the recent-method comparison (Section 7.x, sec:recent).
Reads revision4/outputs/r4_eval_recent.csv and the training logs; writes paper/tables/tab_recent.tex and paper/numbers_r4.tex."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, "prepare_data.py")): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get("CARTA_ROOT", _find_root())  # repository root; set CARTA_ROOT to override
import glob, re, pandas as pd
O4 = f'{ROOT}/revision4/outputs'; PP = f'{ROOT}/paper'
mac = {}
def m(k, v): mac[k] = v
def f(x, d=3): return f'{x:.{d}f}'.replace('-', '$-$')
def sg(x, d=3): return (f'{x:+.{d}f}').replace('-', '$-$').replace('+', '$+$')
def ci(lo, hi, d=3): return f'[{sg(lo, d)}, {sg(hi, d)}]'

T = pd.read_csv(f'{O4}/r4_eval_recent.csv').set_index('model')

# wall-clock training time for 25 fits (5 seeds x 5 folds), from the logged training run
log = sorted(glob.glob(f'{O4}/logs/S.2-recent_*.stdout.txt'))[-1]
done = {}
for line in open(log):
    g = re.match(r'\[\s*(\d+)s\] (\S+) seed (\d) done', line)
    if g: done[(g.group(2), int(g.group(3)))] = int(g.group(1))
order = ['carta_S2', 'gps_S2', 'sgformer_S2', 'nagphormer_S2', 'pegnn_S2', 'instance_S2', 'easyllp_S2']
tt, prev = {}, 0
for k in order:
    tt[k] = done[(k, 4)] - prev; prev = done[(k, 4)]

KEY = {'carta_S2': 'Carta', 'gps_S2': 'Gps', 'sgformer_S2': 'Sgf', 'nagphormer_S2': 'Nag', 'pegnn_S2': 'Peg', 'instance_S2': 'Inst', 'easyllp_S2': 'Easy'}
LAB = {'gps_S2': 'GraphGPS (linear attention)', 'sgformer_S2': 'SGFormer', 'nagphormer_S2': 'NAGphormer', 'pegnn_S2': 'PE-GNN',
       'instance_S2': 'Instance-level loss', 'easyllp_S2': 'EasyLLP'}
CITE = {'gps_S2': 'rampasek2022gps', 'sgformer_S2': 'wu2023sgformer', 'nagphormer_S2': 'chen2023nagphormer', 'pegnn_S2': 'klemmer2023pegnn',
        'instance_S2': 'javanmard2024aggregate', 'easyllp_S2': 'busafekete2023easyllp'}
MET = [('cov_AUC', 'Cov', 3, +1), ('MAE', 'Mae', 2, -1), ('gap_AUC', 'Gap', 3, +1)]

def dcell(r, c, d, sign):
    lo, hi, dd = r[f'lo_{c}_vs_carta_S2'], r[f'hi_{c}_vs_carta_S2'], r[f'd_{c}_vs_carta_S2']
    top = sg(dd, d)
    if lo > 0 or hi < 0:   # interval excludes zero
        top = f"\\textbf{{{top}}}" if (dd * sign) > 0 else f"{top}$^{{\\ast}}$"
    return f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{top}\\\\[-1pt]{{\\scriptsize{ci(lo, hi, d)}}}\\end{{tabular}}"

rows = []
r = T.loc['rule']; rows.append(f"Rule & {f(r.cov_AUC)} & & {f(r.MAE, 2)} & & {f(r.gap_AUC)} & & --\\\\")
r = T.loc['carta_S2']; rows.append(f"\\textbf{{CARTA-S2 (ours)}} & {f(r.cov_AUC)} & & {f(r.MAE, 2)} & & {f(r.gap_AUC)} & & {tt['carta_S2']}\\\\")
for c, s, d, _ in MET: m(f'Rc{KEY["carta_S2"]}{s}', f(r[c], d))
m('RcCartaTime', str(tt['carta_S2']))
rows.append('\\midrule')
rows.append('\\multicolumn{8}{@{}l}{\\emph{Recent graph encoders, with CARTA\'s heads, loss and allocation}}\\\\')
for k in ['gps_S2', 'sgformer_S2', 'nagphormer_S2', 'pegnn_S2', None, 'instance_S2', 'easyllp_S2']:
    if k is None:
        rows.append('\\midrule')
        rows.append('\\multicolumn{8}{@{}l}{\\emph{Recent losses for learning from aggregates, with CARTA\'s encoder and heads}}\\\\')
        continue
    r = T.loc[k]
    cells = []
    for c, s, d, sign in MET:
        cells += [f(r[c], d), dcell(r, c, d, sign)]
        m(f'Rc{KEY[k]}{s}', f(r[c], d)); m(f'Rc{KEY[k]}{s}D', sg(r[f'd_{c}_vs_carta_S2'], d))
        m(f'Rc{KEY[k]}{s}CI', ci(r[f'lo_{c}_vs_carta_S2'], r[f'hi_{c}_vs_carta_S2'], d))
    m(f'Rc{KEY[k]}Time', str(tt[k]))
    rows.append(f"\\quad {LAB[k]}~\\citep{{{CITE[k]}}} & " + ' & '.join(cells) + f" & {tt[k]}\\\\")

note = ''
if 'gpsfull_S2_1seed' in T.index:
    g = T.loc['gpsfull_S2_1seed']
    glog = sorted(glob.glob(f'{O4}/logs/S.2-gpsfull_*.stdout.txt'))[-1]
    gt = [int(re.match(r'\[\s*(\d+)s\]', l).group(1)) for l in open(glog) if re.match(r'\[\s*\d+s\] gpsfull_S2 seed 0 done', l)][0]
    for c, s, d, _ in MET:
        m(f'RcGpsFull{s}', f(g[c], d)); m(f'RcGpsFullRef{s}', f(g[f'{c}_carta_S2_seed0'], d))
    m('RcGpsFullTime', str(gt))
    note = (f" GraphGPS with full softmax attention over all wards was run with one seed as a check (5 fits, {gt}~s): coverage AUC "
            f"{f(g.cov_AUC)}, MAE {f(g.MAE, 2)}, gap AUC {f(g.gap_AUC)}, against {f(g.cov_AUC_carta_S2_seed0)}, {f(g.MAE_carta_S2_seed0, 2)} "
            f"and {f(g.gap_AUC_carta_S2_seed0)} for CARTA-S2 with the same seed.")

tab = r"""\begin{table*}[t]
\centering
\caption{CARTA-S2 against recent graph encoders and recent losses for learning from aggregates (setting S2, census-enumerated target; same region folds, seeds 8000--8004, seed ensembles, no tuning). Each encoder replaces CARTA's message-passing encoder and keeps its hurdle heads, sum-pooling loss and allocation; each loss replaces the sum-pooling loss and keeps CARTA's encoder and heads. $\Delta$: difference from CARTA-S2 with 95\% region-block bootstrap interval (1,000 draws). Bold: interval excludes zero in favour of the alternative; $^{\ast}$: interval excludes zero in favour of CARTA-S2. Time: wall-clock seconds for all 25 fits on the same CPU machine.""" + note + r"""}
\label{tab:recent}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccccr@{}}
\toprule
Model & Coverage AUC $\uparrow$ & $\Delta$ & MAE $\downarrow$ & $\Delta$ & Gap AUC $\uparrow$ & $\Delta$ & Time (s)\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{PP}/tables/tab_recent.tex', 'w').write(tab)
open(f'{PP}/numbers_r4.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))
print(f'{len(mac)} macros'); print(tab)
