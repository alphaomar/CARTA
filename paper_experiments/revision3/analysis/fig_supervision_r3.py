"""Figure 5 (round 3): CARTA-S1 and CARTA-S2 against the amount of supervision, on the paper's three tasks.
Reads revision3/outputs/r3_eval_robust.csv (means of three single seeds; census target; paper partition).
Writes paper/figs/fig2_supervision.pdf (same file name, so the LaTeX source does not change)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, "prepare_data.py")): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get("CARTA_ROOT", _find_root())  # repository root; set CARTA_ROOT to override
import os, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
T = pd.read_csv(f'{ROOT}/revision3/outputs/r3_eval_robust.csv').set_index('model')
INK, MUTED, GRID = '#1f2328', '#6e7781', '#e6e8eb'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6})
levels = [('region', 'region\ntotals'), ('frac0.25', '25%'), ('frac0.5', '50%'), ('all', '100%')]
series = [('S2', 'CARTA-S2', '#1f5aa6', 'o'), ('S1', 'CARTA-S1', '#d4692c', 's')]
panels = [('cov_AUC', 'Coverage AUC (higher is better)'), ('MAE', 'Ward MAE (lower is better)'), ('gap_AUC', 'Gap AUC (higher is better)')]
fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.45))
for a, (col, lab) in zip(ax, panels):
    for key, name, c, mk in series:
        v = [T.loc[f'carta_{key}_{l}', col] for l, _ in levels]
        a.plot(range(4), v, marker=mk, color=c, lw=1.8, ms=5, mec='white', label=name)
    a.axhline(T.loc['rule', col], color=INK, lw=0.9, ls='--')
    a.set_xticks(range(4)); a.set_xticklabels([t for _, t in levels], fontsize=7); a.set_ylabel(lab, fontsize=7.5)
    a.set_xlabel('training districts with totals', fontsize=7)
h, l = ax[0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color=INK, lw=0.9, ls='--')); l.append('rule (district totals)')
fig.legend(h, l, frameon=False, fontsize=7.5, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.92))
fig.savefig(f'{ROOT}/paper/figs/fig2_supervision.pdf'); fig.savefig(f'{ROOT}/paper/figs/fig2_supervision.png', dpi=220)
print('ok')
