# executed inside r3_tables.py (shares m, f, sg, ci, O, PP)
Rb = pd.read_csv(f'{O}/r3_eval_robust.csv').set_index('model')
ALLSET = [('all', 'All training districts'), ('frac0.5', '50\\% of training districts'), ('frac0.25', '25\\% of training districts'),
           ('region', 'Region totals only'), ('tnoise0.1', 'Noisy totals, $\\sigma=0.1$'), ('tnoise0.3', 'Noisy totals, $\\sigma=0.3$'),
           ('tnoise0.5', 'Noisy totals, $\\sigma=0.5$'), ('nolights', 'Without night lights'), ('nobld', 'Without building layers'),
           ('noghslwsf', 'Without GHSL and WSF')]
setting = [x for x in ALLSET if x[0] not in ('frac0.5', 'frac0.25', 'region')]   # supervision levels are in Fig. 5
KK = {'all': 'All', 'frac0.5': 'Half', 'frac0.25': 'Quarter', 'region': 'Region', 'tnoise0.1': 'NoiseLow', 'tnoise0.3': 'NoiseMid', 'tnoise0.5': 'NoiseHigh', 'nolights': 'NoLights', 'nobld': 'NoBld', 'noghslwsf': 'NoGhsl'}
rr = Rb.loc['rule']; rows = [f"Rule (no training) & {f(rr.MAE, 1)} & {f(rr.cov_AUC, 2)} & {f(rr.gap_AUC, 2)} & {f(rr.MAE, 1)} & {f(rr.cov_AUC, 2)} & {f(rr.gap_AUC, 2)}\\\\", '\\midrule']
def b(x, better): return f'\\textbf{{{x}}}' if better else x
for k, lab in ALLSET:
    cells = []
    show = k in dict(setting)
    for s in ('S1', 'S2'):
        r = Rb.loc[f'carta_{s}_{k}']
        cells += [b(f(r.MAE, 1), r.MAE < rr.MAE), b(f(r.cov_AUC, 2), r.cov_AUC > rr.cov_AUC), b(f(r.gap_AUC, 2), r.gap_AUC > rr.gap_AUC)]
        tag = {'S1': 'Sone', 'S2': 'Stwo'}[s]; kk = KK[k]
        m(f'Rb{tag}{kk}Mae', f(r.MAE, 1)); m(f'Rb{tag}{kk}Cov', f(r.cov_AUC, 3)); m(f'Rb{tag}{kk}Gap', f(r.gap_AUC, 3))
    if show: rows.append(f"{lab} & " + ' & '.join(cells) + '\\\\')
    if k in ('all', 'tnoise0.5'): rows.append('\\midrule')
m('RbRuleMae', f(rr.MAE, 2))
tab = r"""\begin{table}[t]
\centering
\caption{Robustness of CARTA-S1 and CARTA-S2 (census-enumerated target; mean of three single seeds, not ensembles, so values differ slightly from Table~\ref{tab:main}; supervision levels are in Fig.~\ref{fig:supervision}). Noisy totals multiply each training district's $T_d$ by $\exp(\varepsilon)$, $\varepsilon\sim N(0,\sigma^2)$; held-out districts are allocated with the published totals. Bold: better than the rule.}
\label{tab:robust}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
& \multicolumn{3}{c}{CARTA-S1} & \multicolumn{3}{c}{CARTA-S2}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Setting & MAE & Cov. & Gap & MAE & Cov. & Gap\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{PP}/tables/tab_robust_r3.tex', 'w').write(tab)

# partition + linkage
Pt = pd.read_csv(f'{O}/r3_eval_partition.csv'); Lk = pd.read_csv(f'{O}/r3_eval_linkage.csv')
rows = []
def drow(r, lab, ref='rule'):
    out = [lab, f(r.cov_AUC), f(r.MAE, 2), f(r.gap_AUC)]
    return out
for k in (1, 2):
    P = Pt[Pt.partition == k].set_index('model')
    for mm, lab in [('rule', 'Rule'), ('linlag_S2', 'Log-linear S2'), ('carta_1P', 'CARTA-1P'), ('carta_S1', 'CARTA-S1'), ('carta_S2', 'CARTA-S2')]:
        r = P.loc[mm]
        if mm == 'rule': rows.append(f"Partition {k}: {lab} & {f(r.cov_AUC)} & & {f(r.MAE, 2)} & & {f(r.gap_AUC)} & \\\\")
        else: rows.append(f"\\quad {lab} & {f(r.cov_AUC)} & {cell(r, 'cov_AUC', 'rule')} & {f(r.MAE, 2)} & {cell(r, 'MAE', 'rule', 2)} & {f(r.gap_AUC)} & {cell(r, 'gap_AUC', 'rule')}\\\\")
        if mm in ('carta_S1', 'carta_S2'):
            tg = {'carta_S1': 'Sone', 'carta_S2': 'Stwo'}[mm] + {1: 'A', 2: 'B'}[k]
            m(f'Pt{tg}Cov', f(r.cov_AUC)); m(f'Pt{tg}Mae', f(r.MAE, 2)); m(f'Pt{tg}Gap', f(r.gap_AUC))
            for c, s, d in (('cov_AUC', 'Cov', 3), ('MAE', 'Mae', 2), ('gap_AUC', 'Gap', 3)):
                m(f'Pt{tg}{s}D', sg(r[f'd_{c}_vs_rule'], d)); m(f'Pt{tg}{s}CI', ci(r[f'lo_{c}_vs_rule'], r[f'hi_{c}_vs_rule'], d))
        if mm == 'rule': m(f'PtRule{ {1: "A", 2: "B"}[k] }Mae', f(r.MAE, 2))
    rows.append('\\midrule')
for thr in (0.90, 0.80):
    P = Lk[np.isclose(Lk.thr, thr)].set_index('model'); tt = {0.90: 'Ninety', 0.80: 'Eighty'}[thr]
    nW = int(P.n_wards.iloc[0]); nD = int(P.n_districts.iloc[0]); m(f'Lk{tt}Wards', f'{nW:,}'); m(f'Lk{tt}Dist', str(nD))
    for mm, lab in [('rule', 'Rule'), ('carta_S1', 'CARTA-S1'), ('carta_S2', 'CARTA-S2')]:
        r = P.loc[mm]
        if mm == 'rule': rows.append(f"Linkage $\\ge${int(thr*100)}\\% ({nW:,} wards): {lab} & {f(r.cov_AUC)} & & {f(r.MAE, 2)} & & {f(r.gap_AUC)} & \\\\")
        else: rows.append(f"\\quad {lab} & {f(r.cov_AUC)} & {cell(r, 'cov_AUC', 'rule')} & {f(r.MAE, 2)} & {cell(r, 'MAE', 'rule', 2)} & {f(r.gap_AUC)} & {cell(r, 'gap_AUC', 'rule')}\\\\")
        tg = {'rule': 'Rule', 'carta_S1': 'Sone', 'carta_S2': 'Stwo'}[mm]
        m(f'Lk{tt}{tg}Cov', f(r.cov_AUC)); m(f'Lk{tt}{tg}Mae', f(r.MAE, 2)); m(f'Lk{tt}{tg}Gap', f(r.gap_AUC))
        if mm != 'rule':
            for c, s, d in (('cov_AUC', 'Cov', 3), ('MAE', 'Mae', 2), ('gap_AUC', 'Gap', 3)):
                m(f'Lk{tt}{tg}{s}D', sg(r[f'd_{c}_vs_rule'], d)); m(f'Lk{tt}{tg}{s}CI', ci(r[f'lo_{c}_vs_rule'], r[f'hi_{c}_vs_rule'], d))
    if thr == 0.90: rows.append('\\midrule')
tab = r"""\begin{table*}[t]
\centering
\caption{Stress tests of the protocol (census-enumerated target; three-seed ensembles). Upper blocks: two new random assignments of regions to the five folds. Lower blocks: lower linkage thresholds, which admit more (mostly urban) districts into training and scoring; totals then count only linked records. $\Delta$: difference from the rule with 95\% region-block interval.}
\label{tab:stress}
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
open(f'{PP}/tables/tab_stress.tex', 'w').write(tab)
