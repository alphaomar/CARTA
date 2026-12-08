"""Figure 4 (round 4): census enumeration vs CARTA-S2 coverage probability in one partly enumerated region.
Both panels share one Blues scale (left: 0 or 1; right: pi_i) and one colour bar; district boundaries in grey;
unenumerated wards holding administrative records marked with orange triangles.
Inputs: revision3/outputs/r3_baseline_preds.csv (CARTA-S2, 5-seed ensemble, held-out folds; NBS-derived, not
redistributed) and GADM 4.1 level-3 boundaries (path in GADM_GPKG). Output: paper/figs/fig6_coverage_<region>.pdf"""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, "prepare_data.py")): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get("CARTA_ROOT", _find_root())  # repository root; set CARTA_ROOT to override
import os, sys, re, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
GPKG = os.environ.get('GADM_GPKG', ROOT + '/data/external/Tanzania_GADM_boundaries.gpkg')  # GADM 4.1 ward polygons (download separately)
reg = sys.argv[1] if len(sys.argv) > 1 else 'Mwanza'
INK, ORANGE = '#1f2328', '#e8590c'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'font.family': 'DejaVu Sans'})
B = pd.read_csv(f'{ROOT}/revision3/outputs/r3_baseline_preds.csv', index_col=0)
pi = B[[c for c in B.columns if re.fullmatch(r'carta_S2_s\d+_pi', c)]].mean(axis=1)
G = gpd.read_file(GPKG, layer='ADM_ADM_3').merge(pd.DataFrame({'enum': B.enum, 'pi': pi, 'admin': B.admin}), left_on='GID_3', right_index=True)
g = G[G.NAME_1 == reg].to_crs(epsg=32736)
dist = g.dissolve('GID_2')
fig = plt.figure(figsize=(6.6, 3.0)); ax = [fig.add_axes([0.0, 0.02, 0.41, 0.86]), fig.add_axes([0.41, 0.02, 0.41, 0.86])]
cax = fig.add_axes([0.85, 0.08, 0.015, 0.55])
for a, col, title in zip(ax, ['enum', 'pi'], ['(a) Enumerated by the SBR census', '(b) CARTA-S2 coverage probability']):
    g.plot(column=col, ax=a, cmap='Blues', vmin=0, vmax=1, edgecolor='white', linewidth=0.15)
    dist.boundary.plot(ax=a, color='#8c959f', linewidth=0.5)
    gap = g[(g.enum == 0) & (g.admin > 0)]; gap.representative_point().plot(ax=a, color=ORANGE, markersize=9, marker='^', zorder=5)
    a.set_title(title, fontsize=8, color=INK, loc='left'); a.set_axis_off()
sm = plt.cm.ScalarMappable(cmap='Blues', norm=plt.Normalize(0, 1)); cb = fig.colorbar(sm, cax=cax)
cb.set_label(r'$\pi_i$ (panel b); 1 = enumerated (panel a)', fontsize=7); cb.ax.tick_params(labelsize=7)
fig.legend([Line2D([], [], marker='^', color=ORANGE, ls='', ms=5)], ['not enumerated,\nholds admin.\nrecords'],
           frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(0.825, 0.97), handletextpad=0.3)
fig.savefig(f'{ROOT}/paper/figs/fig6_coverage_{reg}.pdf'); fig.savefig(f'{ROOT}/paper/figs/fig6_coverage_{reg}.png', dpi=220)
print(reg, len(g), 'wards;', int(((g.enum == 0) & (g.admin > 0)).sum()), 'gap wards')
