"""Generate LaTeX tables and number macros for the manuscript from saved outputs only.
Writes paper/tables/*.tex and paper/numbers.tex (\\newcommand macros used in the text)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import json, re, os, sys, numpy as np, pandas as pd
sys.path.insert(0,ROOT+'/scripts')
O=ROOT+'/outputs'; P=ROOT+'/paper'; os.makedirs(f'{P}/tables',exist_ok=True)
M={}  # macros
def mac(k,v): M[k]=v
def ci(s):
    m=re.findall(r'[-+]?\d*\.\d+',str(s)); return float(m[0]),float(m[1]),float(m[2])
def f2(x): return f'{x:.2f}'
def f3(x): return f'{x:.3f}'
def fci(s,nd=3):
    d,l,h=ci(s); fmt=f'{{:+.{nd}f}}'
    return f"${fmt.format(d)}$ \\scriptsize[{fmt.format(l)}, {fmt.format(h)}]".replace('+-','-')
def sig(s,lower_better=False):
    d,l,h=ci(s); return (h<0) if lower_better else (l>0)

# ---------------- data / linkage ----------------
L=json.load(open(f'{O}/linkage_report.json'))
W=pd.read_csv(f'{O}/wards.csv',index_col=0)
from lib_ds import EVAL, DIST, REG
P12=pd.read_csv(f'{O}/12_two_part_preds.csv',index_col=0)
ev=EVAL; yc=P12.yc.values; en=P12.enum.values; ad=P12.admin.values
mac('nRecords',f"{L['establishments_total']:,}")
mac('shareDirect',f"{100*L['share_direct']:.1f}"); mac('shareParent',f"{100*L['share_via_2022_parent']:.1f}")
mac('shareZnz',f"{100*L['share_unlinked_zanzibar']:.1f}"); mac('shareUnlinkedMain',f"{100*L['share_unlinked_mainland']:.1f}")
mac('mainlandLinked',f"{100*L['mainland_linked_share']:.1f}")
mac('nWards',f"{len(W):,}"); mac('nDistricts',str(W.GID_2.nunique())); mac('nRegions',str(W.GID_1.nunique()))
mac('nEdges',f"{L['edges']:,}")
mac('nEvalWards',f"{int(ev.sum()):,}"); mac('nEvalDistricts',str(len(np.unique(DIST[ev])))); mac('nEvalRegions',str(len(np.unique(REG[ev]))))
mac('shareEnumerated',f"{100*en[ev].mean():.1f}")
mac('nUnenum',f"{int((en[ev]==0).sum()):,}"); mac('nUnenumAdmin',str(int(((en==0)&(ad>0)&ev).sum())))
mac('shareAdmin',f"{100*ad[ev].sum()/W.n.values[ev].sum():.1f}")
mac('nCensusRecordsEval',f"{int(yc[ev].sum()):,}")
pos=pd.Series(W.n.values>0).groupby(DIST).transform('mean').values
mac('zeroShareEval',f"{100*(W.n.values[ev]==0).mean():.0f}")
lit=W.viirs23.values[ev]; q=np.quantile(lit,[1/3,2/3]); z=(W.n.values[ev]==0)
mac('zeroDark',f"{100*z[lit<=q[0]].mean():.0f}"); mac('zeroBright',f"{100*z[lit>q[1]].mean():.0f}")
fe=ev&(pos>=0.9); mac('nFullDistricts',str(len(np.unique(DIST[fe])))); mac('nFullWards',f"{int(fe.sum()):,}")

# ---------------- Table 2: main results (census-enumerated target) ----------------
T=pd.read_csv(f'{O}/13_two_part_eval.csv').set_index('model')
NAMES={'rule':'Rule: $\\sqrt{\\text{lights}\\times\\text{buildings}}$','onepart_gnn':'GNN, one part (totals)',
 'twopart_gnn_S1':'Two-part GNN (totals)','twopart_gnn_S2':'Two-part GNN (totals + coverage counts)',
 'twopart_gnnhier_S2':'Two-part GNN + district context (totals + coverage counts)'}
rows=[]
for m,nm in NAMES.items():
    r=T.loc[m]
    if m=='rule':
        cells=[f2(r.cov_AUC),f2(r.cov_AUC_within_district),f2(r.census_MAE),f2(r.census_MAE_full_enum),f2(r.census_MAE_part_enum),f2(r.gap_AUC_admin_in_unenumerated)]
    else:
        def c(col,val,lb=False,nd=2):
            d,l,h=ci(r['d_'+col]); s=f'{val:.2f}'
            b=sig(r['d_'+col],lb); return (f'\\textbf{{{s}}}' if b else s)+f'\\newline\\scriptsize[{l:+.2f}, {h:+.2f}]'.replace('-','$-$').replace('+','$+$')
        cells=[c('cov_AUC',r.cov_AUC),c('cov_AUC_within_district',r.cov_AUC_within_district),c('census_MAE',r.census_MAE,True),
               c('census_MAE_full_enum',r.census_MAE_full_enum,True),c('census_MAE_part_enum',r.census_MAE_part_enum,True),
               c('gap_AUC_admin_in_unenumerated',r.gap_AUC_admin_in_unenumerated)]
    rows.append(nm+' & '+' & '.join(cells)+' \\\\')
tab=r"""\begin{table*}[t]
\centering
\caption{Main results on the census-enumerated target. Coverage: AUC for whether the SBR census enumerated a ward. Register counts: ward-level MAE of allocated census records, overall and in fully (${\geq}90\%$ of wards with records) and partly enumerated districts. Coverage gaps: AUC for holding administrative records, among wards the census did not enumerate. Seed ensembles of 5 runs; brackets give 95\% region-block bootstrap intervals (1,000 draws) for the paired difference with the rule. Bold: interval excludes zero in the favourable direction.}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}p{4.1cm}p{1.6cm}p{1.6cm}p{1.6cm}p{1.6cm}p{1.6cm}p{1.6cm}@{}}
\toprule
 & \multicolumn{2}{c}{Coverage (AUC $\uparrow$)} & \multicolumn{3}{c}{Register counts (MAE $\downarrow$)} & Gaps (AUC $\uparrow$)\\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-7}
Model & all wards & within district & all & fully enum. & partly enum. & unenum.\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{P}/tables/tab_main.tex','w').write(tab)
for m,k in [('rule','Rule'),('onepart_gnn','One'),('twopart_gnn_S1','TwoSone'),('twopart_gnn_S2','TwoStwo'),('twopart_gnnhier_S2','TwoHier')]:
    r=T.loc[m]
    for col,short in [('cov_AUC','Cov'),('cov_AUC_within_district','CovW'),('census_MAE','Mae'),('census_MAE_full_enum','MaeFull'),('census_MAE_part_enum','MaePart'),
                      ('census_spearman','Rho'),('gap_AUC_admin_in_unenumerated','Gap'),('activity_spearman_vs_admin(mu)','Act'),('expected_count_spearman_vs_admin(lambda)','ActLam')]:
        mac(f'{k}{short}',f'{r[col]:.3f}' if short not in('Mae','MaeFull','MaePart') else f'{r[col]:.2f}')
        if m!='rule':
            d,l,h=ci(r['d_'+col]); mac(f'{k}{short}D',f'{d:+.3f}'.replace('+','$+$').replace('-','$-$') if short not in('Mae','MaeFull','MaePart') else f'{d:+.2f}'.replace('+','$+$').replace('-','$-$'))
            mac(f'{k}{short}CI',(f'[{l:+.3f}, {h:+.3f}]' if short not in('Mae','MaeFull','MaePart') else f'[{l:+.2f}, {h:+.2f}]').replace('+','$+$').replace('-','$-$'))
mac('MaeRedPct',f"{100*(1-T.loc['twopart_gnn_S2'].census_MAE/T.loc['rule'].census_MAE):.0f}")

# ---------------- Table 3: ablations, all-records target ----------------
B=pd.read_csv(f'{O}/07_round2_ensemble_bootstrap.csv').set_index('model')
AB={'rule_sqrt_lights_x_bld':'Rule: $\\sqrt{\\text{lights}\\times\\text{buildings}}$','rf_dasymetric':'Random-forest dasymetric (top-down)',
    'agg_poisson_linear':'Poisson log-linear (totals)','agg_mlp_offset_multitask':'MLP without graph (offset + multi-task)',
    'agg_gnn':'GNN (contiguity)','agg_gnn_hier':'GNN + district context','agg_gnn_hier_multitask':'GNN + district context + multi-task',
    'agg_gnn_hier_offset':'GNN + district context + rule offset','agg_gnn_hier_offset_multitask':'GNN + context + offset + multi-task',
    'oracle_lgbm_supervised':'Reference: LightGBM trained on ward labels'}
rows=[]
for m,nm in AB.items():
    r=B.loc[m]
    if m=='rule_sqrt_lights_x_bld': rows.append(f"{nm} & {r.MAE:.2f} & -- & {r.spearman:.3f} & -- & {r.within_d_spearman:.3f} & {r.top10:.3f}\\\\")
    else:
        def d(col,lb,nd):
            v=r['d_'+col]; l=r['d_'+col+'_lo']; h=r['d_'+col+'_hi']; s=f'{v:+.{nd}f} [{l:+.{nd}f}, {h:+.{nd}f}]'
            ok=(h<0) if lb else (l>0); return f'\\textbf{{{s}}}' if ok else s
        rows.append(f"{nm} & {r.MAE:.2f} & {d('MAE',True,2)} & {r.spearman:.3f} & {d('spearman',False,3)} & {r.within_d_spearman:.3f} & {r.top10:.3f}\\\\")
    if m in ('rule_sqrt_lights_x_bld','agg_mlp_offset_multitask','agg_gnn_hier_offset_multitask'): rows.append('\\midrule')
tab=r"""\begin{table*}[t]
\centering
\caption{Baselines and ablations on all register records (census and administrative). Same folds, seeds and bootstrap as Table~\ref{tab:main}; differences are paired with the rule. Bold: 95\% interval excludes zero in the favourable direction. The last row is trained on ward labels and is a reference, not a competitor.}
\label{tab:ablation}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Model & MAE & $\Delta$MAE [95\% CI] & Spearman & $\Delta$Spearman [95\% CI] & within-district & top-10\%\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
tab=tab.replace('-','-')  # keep
tab=tab.replace(' [',' \\scriptsize[').replace('\\small\n\\begin{tabular}','\\footnotesize\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}').replace('\\end{tabular}','\\end{tabular}}')
tab=re.sub(r'(?<=[ \[{])([+-])(?=\d)',lambda m:'$'+('-' if m.group(1)=='-' else '+')+'$',tab)
open(f'{P}/tables/tab_ablation.tex','w').write(tab)
for m,k in [('agg_gnn','AbGnn'),('agg_gnn_hier_multitask','AbMt'),('oracle_lgbm_supervised','AbOr'),('agg_mlp_offset_multitask','AbMlp'),('rf_dasymetric','AbRf'),('rule_sqrt_lights_x_bld','AbRule'),('agg_poisson_linear','AbLin')]:
    r=B.loc[m]; mac(f'{k}Mae',f'{r.MAE:.2f}'); mac(f'{k}Rho',f'{r.spearman:.3f}'); mac(f'{k}Top',f'{r.top10:.3f}')
    if k!='AbRule':
        for col,s,nd in [('MAE','DMae',2),('spearman','DRho',3)]:
            v,l,h=r['d_'+col],r['d_'+col+'_lo'],r['d_'+col+'_hi']
            mac(f'{k}{s}',f'{v:+.{nd}f}'.replace('-','$-$').replace('+','$+$')); mac(f'{k}{s}CI',f'[{l:+.{nd}f}, {h:+.{nd}f}]'.replace('-','$-$').replace('+','$+$'))

# ---------------- Table 4: supervision and robustness ----------------
S=pd.read_csv(f'{O}/05_scarcity_granularity.csv'); D=pd.read_csv(f'{O}/09_degradation.csv'); M4=pd.read_csv(f'{O}/04_main_per_seed_all.csv')
def cell(df,cond,model):
    x=df[cond&(df.model==model)]; return f"{x.MAE.mean():.1f} / {x.spearman.mean():.3f}" if len(x) else '--'
mods=[('agg_poisson_linear','Poisson'),('agg_gnn','GNN'),('agg_gnn_hier','GNN+ctx'),('agg_gnn_hier_multitask','GNN+ctx+MT')]
rr=[]
rule_all=M4[M4.model=='rule_sqrt_lights_x_bld']
rr.append('All district totals & '+f"{rule_all.MAE.mean():.1f} / {rule_all.spearman.mean():.3f}"+' & '+' & '.join(cell(M4,M4.model==M4.model,m) for m,_ in mods)+'\\\\')
for fr in (0.5,0.25):
    rr.append(f'{int(fr*100)}\\% of training districts & same & '+' & '.join(cell(S,(S.setting=='district_totals')&(S.frac==fr),m) for m,_ in mods)+'\\\\')
rs=S[(S.setting=='region_totals')&(S.model=='rule')]
rr.append('Region totals only & '+f"{rs.MAE.mean():.1f} / {rs.spearman.mean():.3f}"+' & '+' & '.join(cell(S,S.setting=='region_totals',m) for m,_ in mods)+'\\\\')
rr.append('\\midrule')
for lv in ('0.1','0.3','0.5'):
    rr.append(f'Noisy training totals, $\\sigma={lv}$ & same & '+' & '.join(cell(D,(D.test=='noisy_totals')&(D.level.astype(str)==lv),m) for m,_ in mods)+'\\\\')
for lv,nm,fb in [('no_lights','Without night lights','buildings only'),('no_buildings','Without building layers','lights only'),('no_ghsl_wsf','Without GHSL and WSF','unchanged')]:
    rf=D[(D.test=='drop_features')&(D.level==lv)&(D.model=='rule_fallback')]
    rr.append(f'{nm} & {rf.MAE.mean():.1f} / {rf.spearman.mean():.3f} & '+' & '.join(cell(D,(D.test=='drop_features')&(D.level==lv),m) for m,_ in mods)+'\\\\')
tab=r"""\begin{table*}[t]
\centering
\caption{Supervision level and robustness on all register records: ward MAE / Spearman, mean of single seeds (5 seeds for the first row, 3 otherwise). The rule needs no training; with a satellite layer removed it falls back to the remaining layer. Noisy totals multiply each training district's totals by $\exp(\varepsilon)$, $\varepsilon\sim N(0,\sigma^2)$; held-out districts are allocated with the published totals. Dashes: not run.}
\label{tab:robust}
\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
Setting & Rule & Poisson & GNN & GNN + ctx & GNN + ctx + MT\\
\midrule
"""+'\n'.join(rr)+r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
open(f'{P}/tables/tab_robust.tex','w').write(tab)

# ---------------- Table 5: conformal + registration ----------------
cr=[]
for f,nm in [('06_conformal_rule_sqrt.csv','Rule'),('06_conformal_agg_gnn_s.csv','GNN (contiguity)'),('06_conformal_agg_gnn_hier_multitask_s.csv','GNN + ctx + MT')]:
    C=pd.read_csv(f'{O}/{f}')
    cr.append(f"{nm} & {C['cov'].mean():.3f} & {C['width'].mean():.1f} & {C.cov_low.mean():.3f} & {C.cov_mid.mean():.3f} & {C.cov_high.mean():.3f} & {C.cov_mond.mean():.3f} & {C.cov_mond_high.mean():.3f} & {C.width_mond.mean():.1f}\\\\")
    k={'Rule':'CfRule','GNN (contiguity)':'CfGnn','GNN + ctx + MT':'CfMt'}[nm]
    mac(f'{k}Cov',f"{C['cov'].mean():.3f}"); mac(f'{k}W',f"{C['width'].mean():.1f}"); mac(f'{k}High',f"{C.cov_high.mean():.3f}"); mac(f'{k}MondHigh',f"{C.cov_mond_high.mean():.3f}")
    mac(f'{k}Lo',f"{C['cov'].quantile(.05):.2f}"); mac(f'{k}Hi',f"{C['cov'].quantile(.95):.2f}"); mac(f'{k}NCal',f"{C.n_cal.mean():.0f}")
R8=pd.read_csv(f'{O}/08_registration_case.csv'); R8=R8[R8.seed==-1].set_index('method')
RN={'rule_sqrt_lights_x_bld_ens':'Rule','gnn_on_total_counts_ens':'GNN, all records','gnn_unregistered_target_ens':'GNN, unregistered',
    'gnn_hier_mt_unregistered_ens':'GNN+ctx, multi-task','oracle_lgbm_on_ward_unregistered_ens':'LightGBM, ward labels'}
rg=[f"{nm} & {R8.loc[m,'capture@5']:.3f} & {R8.loc[m,'capture@10']:.3f} & {R8.loc[m,'capture@20']:.3f} & {R8.loc[m,'rel_to_oracle@10']:.3f}\\\\" for m,nm in RN.items()]
mac('RegRuleTen',f"{R8.loc['rule_sqrt_lights_x_bld_ens','capture@10']:.3f}"); mac('RegGnnTen',f"{R8.loc['gnn_on_total_counts_ens','capture@10']:.3f}")
mac('RegOrTen',f"{R8.loc['oracle_lgbm_on_ward_unregistered_ens','capture@10']:.3f}"); mac('RegRelRule',f"{R8.loc['rule_sqrt_lights_x_bld_ens','rel_to_oracle@10']:.2f}")
tab=r"""\begin{table*}[t]
\centering
\caption{Split-conformal 90\% intervals for allocated ward counts (all register records). Ward labels from about 10\% of scoring districts (mean """+f"{pd.read_csv(f'{O}/06_conformal_agg_gnn_s.csv').n_cal.mean():.0f}"+r""" wards) calibrate the intervals; coverage is measured on the remaining districts; 500 random calibration draws. Terciles are of the predicted count.}
\label{tab:conformal}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{5}{c}{Split conformal} & \multicolumn{3}{c}{Mondrian by tercile}\\
\cmidrule(lr){2-6}\cmidrule(l){7-9}
Predictions & cover & width & small & mid & large & cover & large & width\\
\midrule
"""+'\n'.join(cr)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{P}/tables/tab_conformal.tex','w').write(tab)
tab=r"""\begin{table}[t]
\centering
\caption{Targeting registration drives: share of unregistered establishments (SBR question 7 answered ``No'') captured by visiting the top 5, 10 or 20\% of scoring wards, after allocating district totals of unregistered establishments. Last column: capture at 10\% relative to the best possible choice. GNN rows are trained on district totals; LightGBM is the reference trained on ward labels. Seed ensembles.}
\label{tab:registration}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Method & @5\% & @10\% & @20\% & rel.\ @10\%\\
\midrule
"""+'\n'.join(rg)+r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{P}/tables/tab_registration.tex','w').write(tab)

# ---------------- coverage subset (round 3) macros ----------------
C11=pd.read_csv(f'{O}/11_coverage_subset.csv')
def g(sub,model,col): return C11[(C11.subset.str.startswith(sub))&(C11.model==model)][col].iloc[0]
mac('SubFullRhoGain',f"{g('fully','agg_gnn_hier_multitask','d_spearman'):+.3f}".replace('+','$+$').replace('-','$-$')); mac('SubFullRhoCI',g('fully','agg_gnn_hier_multitask','d_spearman_ci').replace('+','$+$').replace('-','$-$'))
mac('SubPartRhoGain',f"{g('partly','agg_gnn_hier_multitask','d_spearman'):+.3f}".replace('+','$+$').replace('-','$-$')); mac('SubPartRhoCI',g('partly','agg_gnn_hier_multitask','d_spearman_ci').replace('+','$+$').replace('-','$-$'))
mac('SubPartRhoGainGnn',f"{g('partly','agg_gnn','d_spearman'):+.3f}".replace('+','$+$'))

# ---------------- round-1 allocation rules (all records) ----------------
R1=pd.read_csv(f'{O}/02_benchmark_summary.csv',index_col=0)
for m,k in [('equal','RuEq'),('area','RuArea'),('lights','RuLight'),('buildings','RuBld'),('ghsl_built','RuGhsl'),('sqrt_lights_x_bld','RuSqrt')]:
    mac(f'{k}Mae',f"{R1.loc[m,'MAE_mean']:.2f}"); mac(f'{k}Rho',f"{R1.loc[m,'spearman_mean']:.3f}")
R16=pd.read_csv(f'{O}/16_supervised_coverage_reference.csv').iloc[0]
mac('SupCov',f'{R16.cov_AUC:.3f}'); mac('SupCovW',f'{R16.cov_AUC_within_district:.3f}')

# ---------------- theory checks (17) ----------------
TC=pd.read_csv(f'{O}/17_theory_checks.csv')
def sci(v):
    if v==0: return '0'
    e=int(np.floor(np.log10(abs(v)))); m=v/10**e
    return f'{v:.3f}' if -2<=e<=2 else f'${m:.1f}\\times10^{{{e}}}$'
names=['ThAllocSum','ThCondMean','ThPoisT','ThScaleInv','ThSoftmax','ThGradMu','ThGradA','ThGradK','ThGradSum','ThNonIdLoss','ThNonIdRho','ThQuasiZ','ThVarRel','ThVarRatio','ThRecField','ThLocality','ThFitSec']
for k,(i,r) in zip(names,TC.iterrows()): mac(k,sci(r.value))
mac('ThNonIdRhoAlt',TC.iloc[10].note.split('=')[-1].strip()); mac('ThQuasiN',str(int(TC.iloc[11].N))); mac('ThNonIdN',str(int(TC.iloc[9].N)))
mac('ThMCdraws',f"{int(TC.iloc[1].N):,}")
DESC=[(r'P1',r'Allocation preserves totals: $\max_d|\sum_{i\in d}\hat y_i-T_d|$'),
 (r'P1',r'$\mathbb{E}[y_i\mid T_d=t]$ vs.\ $t\lambda_i/\Lambda_d$, max abs.\ error (Monte Carlo, 45-ward district, $t=8$)'),
 (r'P1',r'$T_d\sim\mathrm{Poisson}(\Lambda_d)$: max of $|\bar T-\Lambda_d|$, $|s^2_T-\Lambda_d|$ ($\Lambda_d=8$)'),
 (r'P2',r'Allocation unchanged by per-district rescaling of $\boldsymbol\lambda$, max abs.\ change'),
 (r'P2',r'Allocation $=T_d\,\mathrm{softmax}_{d}(\log\boldsymbol\lambda)$, max abs.\ difference'),
 (r'P3',r'$\partial\mathcal{L}_T/\partial\log\mu_i=(\lambda_i-\hat y_i)/Z_T$, max abs.\ error vs.\ autograd'),
 (r'P3',r'$\partial\mathcal{L}_T/\partial a_i=(1-\pi_i)(\lambda_i-\hat y_i)/Z_T$, max abs.\ error'),
 (r'P3',r'$\partial\mathcal{L}_K/\partial a_i=\pi_i(1-\pi_i)(1-K_d/\Pi_d)/Z_K$, max abs.\ error'),
 (r'P3',r'$\sum_{i\in d}\partial\mathcal{L}_T/\partial\log\mu_i=(\Lambda_d-T_d)/Z_T$, max abs.\ error'),
 (r'T1',r'Loss change after re-splitting $(\pi,\mu)$ with every $\lambda_i$ and $\Pi_d$ fixed (districts)'),
 (r'C2',r'Spearman of $\mu$ with administrative records: fitted split (value) vs.\ equal-loss alternative ('+TC.iloc[10].note.split('=')[-1].strip()+')'),
 (r'P4',r'Quasi-score $\mathbb{E}[1-K_d/\Pi_d]=0$: max $|\text{mean}|/\text{s.e.}$ over districts (4,000 draws)'),
 (r'P4',r'Simulated $\mathrm{Var}(K_d)$ vs.\ $\sum_i\pi_i(1-\pi_i)$, median relative error'),
 (r'P4',r'$\mathrm{Var}(K_d)/\Pi_d$, median over districts ($\le1$ by Proposition~\ref{prop:quasi})'),
 (r'P5',r'Mean size of the two-hop receptive field (wards)'),
 (r'P5',r'Output change at a ward when only wards outside its two-hop field change'),
 (r'Cost',r'Seconds to train one two-part model on one fold (CPU)')]
rows=[f"{a} & {b} & {int(r.N):,} & {sci(r.value)}\\\\" for (a,b),(i,r) in zip(DESC,TC.iterrows())]
tab=r"""\begin{table*}[t]
\centering
\caption{Numerical validation of the theoretical results (Section~\ref{sec:theory}) on a two-part model trained on fold 1 (seed 8000). Identities must hold to machine precision; Monte Carlo checks use seed 1717. P = Proposition, T = Theorem, C = Corollary.}
\label{tab:theorycheck}
\footnotesize
\begin{tabular}{@{}lp{11.2cm}rr@{}}
\toprule
Result & Check & $N$ & Value\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{P}/tables/tab_theorycheck.tex','w').write(tab)
# write macros
with open(f'{P}/numbers.tex','w') as fh:
    fh.write('% generated by scripts/15_paper_tables.py from outputs/*.csv -- do not edit by hand\n')
    for k,v in M.items(): fh.write(f'\\newcommand{{\\N{k}}}{{{v}}}\n')
print(len(M),'macros;', sorted(os.listdir(f'{P}/tables')))
