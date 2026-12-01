"""Round-3 tables and macros, generated only from revision3/outputs/*.csv. Writes paper/numbers_r3.tex and
paper/tables/tab_r3_*.tex. Run after r3_eval.py (main, knoise, robust, partition, linkage), r3_conformal.py, r3_perm.py."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import os, numpy as np, pandas as pd
O = ROOT+'/revision3/outputs'; PP = ROOT+'/paper'
mac = {}
def m(k, v): mac[k] = v
def f(x, d=3): return f'{x:.{d}f}'.replace('-', '$-$')
def sg(x, d=3): return (f'{x:+.{d}f}').replace('-', '$-$').replace('+', '$+$')
def ci(lo, hi, d=3): return f'[{sg(lo, d)}, {sg(hi, d)}]'
def cell(r, c, ref, d=3):
    return f"{sg(r[f'd_{c}_vs_{ref}'], d)} {{\\scriptsize{ci(r[f'lo_{c}_vs_{ref}'], r[f'hi_{c}_vs_{ref}'], d)}}}"

# ---------- main: baselines with K_d and supervised references (R3.2, R3.6)
T = pd.read_csv(f'{O}/r3_eval_main.csv').set_index('model')
names = [('rule', 'Rule'), ('rule_K', 'Rule + $K_d$ truncation'), ('linlag_S1', 'Two-part log-linear, S1'), ('linlag_S2', 'Two-part log-linear, S2'),
         ('linlag_S2_K', 'Two-part log-linear, S2 + $K_d$ trunc.'), ('carta_1P', 'CARTA-1P'), ('carta_S1', 'CARTA-S1'), ('carta_S2', 'CARTA-S2'),
         ('carta_S2_K', 'CARTA-S2 + $K_d$ trunc.'), ('carta_sup', 'CARTA trained on ward labels'), ('lgbm_sup_cov', 'LightGBM classifier on ward labels')]
rows = []
for k, lab in names:
    r = T.loc[k]
    if k == 'carta_S2': rows.append(f"\\textbf{{{lab}}} & \\textbf{{{f(r.cov_AUC)}}} & -- & \\textbf{{{f(r.MAE, 2)}}} & -- & \\textbf{{{f(r.gap_AUC)}}} & --\\\\")
    elif k == 'lgbm_sup_cov': rows.append(f"{lab} & {f(r.cov_AUC)} & {cell(r, 'cov_AUC', 'carta_S2')} & n/a & & {f(r.gap_AUC)} & {cell(r, 'gap_AUC', 'carta_S2')}\\\\")
    else: rows.append(f"{lab} & {f(r.cov_AUC)} & {cell(r, 'cov_AUC', 'carta_S2')} & {f(r.MAE, 2)} & {cell(r, 'MAE', 'carta_S2', 2)} & {f(r.gap_AUC)} & {cell(r, 'gap_AUC', 'carta_S2')}\\\\")
    if k in ('linlag_S2_K', 'carta_S2_K'): rows.append('\\midrule')
tab = r"""\begin{table*}[t]
\centering
\caption{Where the S2 gain comes from (census-enumerated target; same folds, seeds and bootstrap as Table~\ref{tab:main}). $\Delta$: difference from CARTA-S2 with 95\% region-block interval. ``$K_d$ trunc.'': in each held-out district only the $K_d$ wards with the highest coverage score receive records, in proportion to the model's intensity (rule: to the rule weights). The last two rows use ward labels of the training regions and are references, not competitors; the LightGBM classifier gives no counts.}
\label{tab:r3base}
\footnotesize
\begin{tabular}{@{}lcccccc@{}}
\toprule
Model & Coverage AUC & $\Delta$ & MAE & $\Delta$ & Gap AUC & $\Delta$\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{PP}/tables/tab_r3_base.tex', 'w').write(tab)
for k, p in [('rule_K', 'RuleK'), ('linlag_S2', 'LinStwo'), ('linlag_S1', 'LinSone'), ('carta_S2_K', 'StwoK'), ('carta_sup', 'Sup'), ('lgbm_sup_cov', 'Lgb'), ('carta_1P', 'OneP')]:
    r = T.loc[k]
    m(f'Rt{p}Cov', f(r.cov_AUC)); m(f'Rt{p}Mae', f(r.MAE, 2)); m(f'Rt{p}Gap', f(r.gap_AUC))
    for c, s, d in (('cov_AUC', 'Cov', 3), ('MAE', 'Mae', 2), ('gap_AUC', 'Gap', 3)):
        m(f'Rt{p}{s}D', sg(r[f'd_{c}_vs_carta_S2'], d)); m(f'Rt{p}{s}CI', ci(r[f'lo_{c}_vs_carta_S2'], r[f'hi_{c}_vs_carta_S2'], d))
r = T.loc['rule_K']; m('RtRuleKMaeDRule', sg(r.d_MAE_vs_rule, 2)); m('RtRuleKMaeCIRule', ci(r.lo_MAE_vs_rule, r.hi_MAE_vs_rule, 2))

# ---------- K_d noise (R3.1)
K = pd.read_csv(f'{O}/r3_eval_knoise.csv').set_index('model')
for k, p in [('carta_S2_knoise0.1', 'Kn'), ('carta_S2_knoise0.3', 'Knn'), ('carta_S2_kscale0.8', 'Ksc')]:
    r = K.loc[k]; m(f'Rt{p}Cov', f(r.cov_AUC)); m(f'Rt{p}Mae', f(r.MAE, 2)); m(f'Rt{p}Gap', f(r.gap_AUC))
    for c, s, d in (('cov_AUC', 'Cov', 3), ('MAE', 'Mae', 2), ('gap_AUC', 'Gap', 3)):
        m(f'Rt{p}{s}D', sg(r[f'd_{c}_vs_carta_S2'], d)); m(f'Rt{p}{s}CI', ci(r[f'lo_{c}_vs_carta_S2'], r[f'hi_{c}_vs_carta_S2'], d))
        m(f'Rt{p}{s}DR', sg(r[f'd_{c}_vs_rule'], d)); m(f'Rt{p}{s}CIR', ci(r[f'lo_{c}_vs_rule'], r[f'hi_{c}_vs_rule'], d))

# ---------- permutation tests (R3.4)
P = pd.read_csv(f'{O}/r3_perm.csv')
for _, r in P.iterrows():
    key = ('Stwo' if r.model == 'carta_S2' else 'Sone') + {'cov': 'Cov', 'MAE': 'Mae', 'gap': 'Gap'}[r.metric]
    m(f'Pm{key}P', f'{r.p_perm:.4f}'); m(f'Pm{key}H', f'{r.p_holm:.3f}'); m(f'Pm{key}Fav', f'{int(r.regions_favourable)}'); m(f'Pm{key}N', f'{int(r.n_regions)}')

# ---------- conformal (R3.3, R3.7): replaces the old Table 7
C = pd.read_csv(f'{O}/r3_conformal.csv')
lab = {'rule': 'Rule', 'carta_1P': 'CARTA-1P', 'carta_S1': 'CARTA-S1', 'carta_S2': 'CARTA-S2'}
vl = {'split': 'split', 'mondrian': 'Mondrian', 'district': 'one per district'}
rows = []
for mm in ['rule', 'carta_1P', 'carta_S1', 'carta_S2']:
    for v in ['split', 'mondrian', 'district']:
        r = C[(C.model == mm) & (C.variant == v)].iloc[0]
        rows.append(f"{lab[mm] if v == 'split' else ''} & {vl[v]} & {f(r.cover)} & [{f(r.cover_p5, 2)}, {f(r.cover_p95, 2)}] & {f(r.cover_district)} & {f(r.cover_top_tercile)} & {f(r.width, 1)}\\\\")
    rows.append('\\midrule' if mm != 'carta_S2' else '')
tab = r"""\begin{table}[t]
\centering
\caption{Split-conformal 90\% intervals for allocated census counts. Calibration: ward labels from a random 10\% of scoring districts (""" + str(int(C.n_cal_districts.iloc[0])) + r""" districts), 500 draws; coverage on the remaining scoring wards. ``One per district'' uses one random ward per calibration district \citep{dunn2023hierarchical}. 5--95\%: spread of coverage across draws. District: coverage averaged over test districts with equal weight. Top: coverage in the top tercile of predicted counts.}
\label{tab:conformal}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
Model & Calibration & Cover & 5--95\% & District & Top & Width\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{PP}/tables/tab_conformal.tex', 'w').write(tab)
for mm, p in [('rule', 'Rule'), ('carta_S2', 'Stwo'), ('carta_1P', 'OneP')]:
    for v, q in [('split', 'Sp'), ('mondrian', 'Mo'), ('district', 'Di')]:
        r = C[(C.model == mm) & (C.variant == v)].iloc[0]
        m(f'Cf{p}{q}Cov', f(r.cover)); m(f'Cf{p}{q}Lo', f(r.cover_p5, 2)); m(f'Cf{p}{q}Hi', f(r.cover_p95, 2)); m(f'Cf{p}{q}W', f(r.width, 1))
        m(f'Cf{p}{q}Top', f(r.cover_top_tercile)); m(f'Cf{p}{q}Dist', f(r.cover_district))
m('CfNCalDist', str(int(C.n_cal_districts.iloc[0])))

# ---------- later stages (robust, partition, linkage) if present
exec(open(ROOT+'/revision3/analysis/r3_tables_part2.py').read()) if os.path.exists(f'{O}/r3_eval_robust.csv') else None
open(f'{PP}/numbers_r3.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in mac.items()) + '\n')
print(len(mac), 'macros')
