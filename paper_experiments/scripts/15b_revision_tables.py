"""[revision v3] Executed inside 15_paper_tables.py (shares mac(), ci(), P, O). Builds from saved outputs only:
theory-validation table (v3 numbering), backbone and sensitivity table, and macros for the revision analyses
(R1.1 dispersion/BLP, R1.3 nested gap selection, R1.5 S1 offset, R1.6 paired tests, R1.13 excluded districts)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
RV=ROOT+'/revision/outputs'
def pm(x,nd=3): return (f'{x:+.{nd}f}').replace('+','$+$').replace('-','$-$')
def pmci(l,h,nd=3): return f'[{pm(l,nd)}, {pm(h,nd)}]'
def cistr(s):  # '+0.237 [+0.176, +0.297]' -> (d,l,h)
    m=re.findall(r'[-+]?\d*\.\d+',str(s)); return float(m[0]),float(m[1]),float(m[2])
def sci(v):
    if v==0: return '0'
    e=int(np.floor(np.log10(abs(v)))); m=v/10**e
    return f'{v:.3f}' if -2<=e<=2 else f'${m:.1f}\\times10^{{{e}}}$'

# ---------------- theory checks (17) ----------------
TC=pd.read_csv(f'{O}/17_theory_checks.csv')
names=['ThAllocSum','ThCondMean','ThPoisT','ThScaleInv','ThSoftmax','ThGradMu','ThGradA','ThGradK','ThGradSum','ThNonIdLoss','ThNonIdRho','ThQuasiZ','ThVarRel','ThVarRatio','ThRecField','ThLocality','ThFitSec']
TV={k:r.value for k,(i,r) in zip(names,TC.iterrows())}
for k,v in TV.items(): mac(k,sci(v))
mac('ThNonIdRhoAlt',TC.iloc[10].note.split('=')[-1].strip()); mac('ThQuasiN',str(int(TC.iloc[11].N))); mac('ThNonIdN',str(int(TC.iloc[9].N)))
mac('ThMCdraws',f"{int(TC.iloc[1].N):,}")

# ---------------- R1.1 ----------------
DP=pd.read_csv(f'{RV}/r1_1_dispersion.csv'); dp=DP[DP.seed==-1].iloc[0]
mac('DispPois',f'{dp.pearson_dispersion_poisson:.0f}'); mac('DispHurdle',f'{dp.pearson_dispersion_hurdle_phi1:.0f}'); mac('RatioTL',f'{dp.median_ratio_T_over_Lambda:.2f}')
mac('DispMin',f"{DP[DP.seed>=0].pearson_dispersion_poisson.min():.0f}"); mac('DispMax',f"{DP[DP.seed>=0].pearson_dispersion_poisson.max():.0f}")
BL=pd.read_csv(f'{RV}/r1_1_blp_alloc.csv').set_index('allocation')
for phi,k in [('1','One'),('10','Ten'),('100','Hund')]:
    r=BL.loc[f'hurdle_BLP_phi{phi}']
    for col,sk in [('MAE','Mae'),('MAE_full','Full'),('MAE_part','Part')]:
        d,l,h=cistr(r['d_'+col]); mac(f'Blp{k}{sk}D',pm(d,2)); mac(f'Blp{k}{sk}CI',pmci(l,h,2))
    mac(f'Blp{k}Mae',f'{r.MAE:.2f}')
SM=pd.read_csv(f'{RV}/r1_1_simulation.csv').iloc[0]
mac('SimMseProp',f'{SM.mse_proportional:.1f}'); mac('SimMseBlp',f'{SM.mse_blp:.1f}'); mac('SimShare',f'{int(round(SM.share_reps_blp_lower_mse*SM.replicates))}'); mac('SimReps',str(int(SM.replicates)))

# ---------------- R1.3 ----------------
GS=pd.read_csv(f'{RV}/r1_3_gap_selection.csv').set_index('scorer'); CH=pd.read_csv(f'{RV}/r1_3_gap_choices.csv')
mac('GapNested',f"{GS.loc['nested_selection'].gap_AUC_pooled_fold_percentiles:.3f}"); d,l,h=cistr(GS.loc['nested_selection'].d_vs_rule); mac('GapNestedD',pm(d)); mac('GapNestedCI',pmci(l,h))
mac('GapRulePct',f"{GS.loc['rule'].gap_AUC_pooled_fold_percentiles:.3f}")
for sc,k in [('onepart_lambda','One'),('twopart_S2_mu','StwoMu'),('twopart_S1_mu','SoneMu'),('twopart_ctx_S2_mu','CtxMu')]:
    mac(f'GapPct{k}',f"{GS.loc[sc].gap_AUC_pooled_fold_percentiles:.3f}"); d,l,h=cistr(GS.loc[sc].d_vs_rule); mac(f'GapPct{k}D',pm(d)); mac(f'GapPct{k}CI',pmci(l,h))
mac('GapNestedFolds',str(int((CH.chosen=='twopart_S2_lambda').sum()))); mac('GapInnerLo',f"{CH.inner_auc_twopart_S2_lambda.min():.3f}"); mac('GapInnerHi',f"{CH.inner_auc_twopart_S2_lambda.max():.3f}")
GX=pd.read_csv(f'{RV}/r1_3b_gap_extra.csv').set_index('scorer')
for sc,k in [('twopart_S1_lambda (totals-only offset)','SoneLam'),('twopart_S2_lambda (totals-only offset)','StwoLamT'),('twopart_S1_lambda (v2 offset)','SoneLamOld')]:
    mac(f'GapPct{k}',f"{GX.loc[sc].gap_AUC_pooled_fold_percentiles:.3f}"); d,l,h=cistr(GX.loc[sc].d_vs_rule); mac(f'GapPct{k}D',pm(d)); mac(f'GapPct{k}CI',pmci(l,h))

# ---------------- R1.5 S1 offset ----------------
S1=pd.read_csv(f'{RV}/tv_s1fix_eval.csv').set_index('model')
for m,k in [('twopart_sage_S1_offK','SoneOffK'),('twopart_sage_S1_offT','SoneOffT'),('twopart_sage_S2_offT','StwoOffT')]:
    r=S1.loc[m]; mac(f'{k}Cov',f'{r.cov_AUC:.3f}'); mac(f'{k}CovW',f'{r.cov_AUC_within_district:.3f}'); mac(f'{k}Mae',f'{r.census_MAE:.2f}')
    d,l,h=cistr(r.d_census_MAE); mac(f'{k}MaeD',pm(d,2)); mac(f'{k}MaeCI',pmci(l,h,2))
    d,l,h=cistr(r.d_cov_AUC); mac(f'{k}CovD',pm(d)); mac(f'{k}CovCI',pmci(l,h))

# ---------------- R1.6 ----------------
PR=pd.read_csv(f'{RV}/r1_6_paired.csv')
def pr(c,m): return PR[(PR.comparison==c)&(PR.metric==m)].iloc[0]
for c,m,k,nd in [('S2 minus supervised reference','coverage_AUC','SupDiffCov',3),('S2 minus supervised reference','coverage_AUC_within_district','SupDiffCovW',3),
                 ('two-part S2 minus one-part','MAE_all','TwoOneMae',2),('two-part S2 minus one-part','MAE_full','TwoOneFull',2),('two-part S2 minus one-part','MAE_part','TwoOnePart',2)]:
    r=pr(c,m); mac(k,pm(r['diff'],nd)); mac(k+'CI',pmci(r.ci_lo,r.ci_hi,nd))

# ---------------- R1.13 ----------------
EX=pd.read_csv(f'{RV}/r1_13_excluded.csv').set_index('group'); EF=pd.read_csv(f'{RV}/r1_13_excluded_features.csv',index_col=0)
mac('ExclMainDist',str(int(EX.loc['excluded: mainland'].districts))); mac('ExclMainWards',str(int(EX.loc['excluded: mainland'].wards)))
mac('ExclZnzDist',str(int(EX.loc['excluded: Zanzibar'].districts))); mac('ExclZnzWards',str(int(EX.loc['excluded: Zanzibar'].wards)))
mac('ExclMainRecShare',f"{100*EX.loc['excluded: mainland'].linked_records/(EX.loc['excluded: mainland'].linked_records+EX.loc['included (scoring)'].linked_records):.0f}")
mac('LightIncl',f"{EF.loc['viirs23','included']:.1f}"); mac('LightExcl',f"{EF.loc['viirs23','excluded_mainland']:.1f}")
mac('RecMedIncl',f"{EF.loc['n','included']:.0f}"); mac('RecMedExcl',f"{EF.loc['n','excluded_mainland']:.1f}")

# ---------------- R1.2 / R1.7: backbones and sensitivity ----------------
if os.path.exists(f'{RV}/tv_sens_eval_v3.csv'):
    BB=pd.read_csv(f'{RV}/tv_backbones_eval_v3.csv').set_index('model'); SE=pd.read_csv(f'{RV}/tv_sens_eval_v3.csv').set_index('model')
    def cell(r,col,lb=False,nd=3):
        d,l,h=cistr(r['d_'+col]); v=r[col]; s=f'{v:.{nd}f}'; ok=(h<0) if lb else (l>0)
        return (f'\\textbf{{{s}}}' if ok else s)
    BN={'sage':'Mean aggregation (main)','gcn':'GCN','gat':'GAT, 4 heads','appnp':'APPNP ($K{=}10$)','sgc':'SGC ($\\hat{\\mathbf{A}}^2\\mathbf{X}$)','mlplag':'No graph, lagged features','mlp':'No graph'}
    rows=[]
    for b,nm in BN.items():
        o=BB.loc[f'onepart_{b}']; t=BB.loc[f'twopart_{b}_S2']
        rows.append(f"{nm} & {cell(o,'census_MAE',True,2)} & {cell(o,'gap_AUC_admin_in_unenumerated')} & {cell(t,'cov_AUC')} & {cell(t,'census_MAE',True,2)} & {cell(t,'gap_AUC_admin_in_unenumerated')}\\\\")
        for col,sk in [('cov_AUC','Cov'),('census_MAE','Mae'),('gap_AUC_admin_in_unenumerated','Gap')]:
            mac(f'Bb{b.capitalize()}{sk}',f"{t[col]:.3f}" if sk!='Mae' else f"{t[col]:.2f}"); mac(f'Bb{b.capitalize()}One{sk}',f"{o[col]:.3f}" if sk!='Mae' else f"{o[col]:.2f}")
    r=BB.loc['rule']; rows.insert(0,f"Rule (no training) & {r.census_MAE:.2f} & {r.gap_AUC_admin_in_unenumerated:.3f} & {r.cov_AUC:.3f} & {r.census_MAE:.2f} & {r.gap_AUC_admin_in_unenumerated:.3f}\\\\ \\midrule")
    SN={'twopart_S2_gamma0.5':'$\\gamma=0.5$','twopart_S2_gamma2.0':'$\\gamma=2$','twopart_S2_h32':'width 32','twopart_S2_h128':'width 128','twopart_S2_L1':'1 layer','twopart_S2_L3':'3 layers'}
    srows=[]
    for m,nm in SN.items():
        t=SE.loc[m]; srows.append(f"{nm} & & & {cell(t,'cov_AUC')} & {cell(t,'census_MAE',True,2)} & {cell(t,'gap_AUC_admin_in_unenumerated')}\\\\")
    mac('SensCovLo',f"{SE.loc[list(SN)].cov_AUC.min():.3f}"); mac('SensCovHi',f"{SE.loc[list(SN)].cov_AUC.max():.3f}")
    mac('SensMaeLo',f"{SE.loc[list(SN)].census_MAE.min():.2f}"); mac('SensMaeHi',f"{SE.loc[list(SN)].census_MAE.max():.2f}")
    mac('SensGapLo',f"{SE.loc[list(SN)].gap_AUC_admin_in_unenumerated.min():.3f}"); mac('SensGapHi',f"{SE.loc[list(SN)].gap_AUC_admin_in_unenumerated.max():.3f}")
    tab=r"""\begin{table*}[t]
    \centering
    \caption{Message-passing layers and sensitivity (census-enumerated target; same folds, seeds 8000--8004, seed ensembles). Every layer uses the same encoder, heads, loss and training. Gap: AUC of the expected census count among unenumerated wards. Bold: the 95\% region-bootstrap interval of the difference from the rule excludes zero in the favourable direction. Lower block: the two-part S2 model with mean aggregation, changing one setting at a time (defaults: $\gamma=1$, width 64, 2 layers).}
    \label{tab:backbones}
    \footnotesize
    \begin{tabular}{@{}lccccc@{}}
    \toprule
     & \multicolumn{2}{c}{One part (S1)} & \multicolumn{3}{c}{CARTA, two parts (S2)}\\
    \cmidrule(lr){2-3}\cmidrule(l){4-6}
    Layer / setting & MAE $\downarrow$ & Gap AUC $\uparrow$ & Coverage AUC $\uparrow$ & MAE $\downarrow$ & Gap AUC $\uparrow$\\
    \midrule
    """+'\n'.join(rows)+r"""
    \midrule
    """+'\n'.join(srows)+r"""
    \bottomrule
    \end{tabular}
    \end{table*}
    """
    open(f'{P}/tables/tab_backbones.tex','w').write(tab)


# ---------------- theory table v3 ----------------
def row(res,txt,n,val): return f"{res} & {txt} & {n} & {val}\\\\"
th=[r"\multicolumn{4}{@{}l}{\emph{Exact identities (implementation checks)}}\\",
 row('P1, P2',r'Totals preserved; allocation invariant to per-district rescaling; equals $T_d\,\mathrm{softmax}(\log\boldsymbol\lambda_d)$ (max abs.\ error)',f"{int(TC.iloc[0].N):,}",sci(max(TV['ThAllocSum'],TV['ThScaleInv'],TV['ThSoftmax']))),
 row('P4',r'Four gradient identities vs.\ automatic differentiation (max abs.\ error)',f"{int(TC.iloc[5].N):,}",sci(max(TV['ThGradMu'],TV['ThGradA'],TV['ThGradK'],TV['ThGradSum']))),
 row('P5',r'Output change at a ward when only wards outside its two-hop field change; mean field size '+f"{TV['ThRecField']:.2f}"+' wards',f"{int(TC.iloc[15].N):,}",sci(TV['ThLocality'])),
 row('T1',r'Loss change after re-splitting $(\pi,\mu)$ with every $\lambda_i$ and $\Pi_d$ fixed',str(int(TC.iloc[9].N)),sci(TV['ThNonIdLoss'])),
 r"\midrule\multicolumn{4}{@{}l}{\emph{Probabilistic statements (Monte Carlo or simulation)}}\\",
 row('P1',r'$\mathbb{E}[y_i\mid T_d=t]$ vs.\ $t\lambda_i/\Lambda_d$, max abs.\ error (45-ward district, $t=8$)',f"{int(TC.iloc[1].N):,}",sci(TV['ThCondMean'])),
 row('P3(i)',r'Coverage score $\mathbb{E}[1-K_d/\Pi_d]=0$: max $|\text{mean}|/\text{s.e.}$ over districts (Bonferroni bound $\approx3.6$)',str(int(TC.iloc[11].N)),sci(TV['ThQuasiZ'])),
 row('P3(ii)',r'$\mathrm{Var}(K_d)/\Pi_d$, median over districts (bounded by 1)',str(int(TC.iloc[13].N)),sci(TV['ThVarRatio'])),
 row('P3(iii)',r'Simulated hurdle counts ($\phi=1$): MSE of proportional allocation / of Eq.~\eqref{eq:blp}; Eq.~\eqref{eq:blp} lower in '+f"{int(round(SM.share_reps_blp_lower_mse*SM.replicates))}/{int(SM.replicates)}"+' replicates',f"{int(SM.replicates)}",f"{SM.mse_proportional:.0f} / {SM.mse_blp:.0f}"),
 row('C2',r'Spearman of $\mu$ with administrative records: fitted split / equal-loss alternative',str(int(TC.iloc[10].N)),f"{TV['ThNonIdRho']:.3f} / {TC.iloc[10].note.split('=')[-1].strip()}"),
 r"\midrule\multicolumn{4}{@{}l}{\emph{Assumption diagnostics on held-out districts}}\\",
 row('A2',r'Pearson dispersion of $T_d$ under the Poisson working model, $\overline{(T_d-\Lambda_d)^2/\Lambda_d}$ (1 if Poisson)',str(int(dp.n_districts)),f'{dp.pearson_dispersion_poisson:.0f}'),
 row('A1, P3(ii)',r'Same with the hurdle variance $V_d$ ($\phi=1$) in the denominator',str(int(dp.n_districts)),f'{dp.pearson_dispersion_hurdle_phi1:.0f}'),
 row('P3(iii)',r'Census MAE of Eq.~\eqref{eq:blp} minus proportional allocation, $\phi=1$ / $10$ / $100$',f"{int(ev.sum()):,}",f"{BL.loc['hurdle_BLP_phi1'].MAE-BL.loc['proportional'].MAE:+.2f} / {BL.loc['hurdle_BLP_phi10'].MAE-BL.loc['proportional'].MAE:+.2f} / {BL.loc['hurdle_BLP_phi100'].MAE-BL.loc['proportional'].MAE:+.2f}".replace('-','$-$').replace('+','$+$')),
 r"\midrule",
 row('Cost',r'Seconds to train one two-part model on one fold (CPU)','1',sci(TV['ThFitSec']))]
tab=r"""\begin{table*}[t]
\centering
\caption{Checks of the theoretical results (Section~\ref{sec:theory}). Upper block: identities that hold by construction, verified on a trained two-part model (fold 1, seed 8000). Middle block: probabilistic statements checked by Monte Carlo (seed 1717) or simulation (seed 1111). Lower block: diagnostics of the working assumptions on the 142 held-out scoring districts. P = Proposition, T = Theorem, C = Corollary, A = Assumption.}
\label{tab:theorycheck}
\footnotesize
\begin{tabular}{@{}lp{11.4cm}rr@{}}
\toprule
Result & Check & $N$ & Value\\
\midrule
"""+'\n'.join(th)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{P}/tables/tab_theorycheck.tex','w').write(tab)

# ---------------- headline helpers (v3) ----------------
mac('MaeRedPctSone',f"{100*(1-T.loc['twopart_gnn_S1'].census_MAE/T.loc['rule'].census_MAE):.0f}")
# ---------------- R1.2 paired: message passing vs lagged features and GAT ----------------
P2=pd.read_csv(f'{RV}/r1_2_paired.csv')
for a,b,k in [('twopart_sage_S2','twopart_mlplag_S2','MpLag'),('twopart_sage_S2','twopart_gat_S2','MpGat'),('onepart_sage','onepart_mlplag','MpLagOne')]:
    for met,sk,nd in [('coverage_AUC','Cov',3),('census_MAE','Mae',2),('gap_AUC','Gap',3)]:
        r=P2[(P2['first']==a)&(P2['second']==b)&(P2.metric==met)].iloc[0]; mac(f'{k}{sk}',pm(r['diff'],nd)); mac(f'{k}{sk}CI',pmci(r.ci_lo,r.ci_hi,nd))
# ---------------- attention extension (20 Nov 2026) ----------------
if os.path.exists(f'{RV}/tv_attention_eval_v3.csv'):
    AT=pd.read_csv(f'{RV}/tv_attention_eval_v3.csv').set_index('model'); AP=pd.read_csv(f'{RV}/attention_paired.csv')
    AN={'attsage':'Attention-weighted neighbours + self weight','transconv':'Transformer-style graph attention + self weight','gatv2':'GATv2, 4 heads','sage_datt':'Mean aggregation + district self-attention'}
    arows=[]
    for b,nm in AN.items():
        o=AT.loc[f'onepart_{b}']; t=AT.loc[f'twopart_{b}_S2']
        arows.append(f"{nm} & {cell(o,'census_MAE',True,2)} & {cell(o,'gap_AUC_admin_in_unenumerated')} & {cell(t,'cov_AUC')} & {cell(t,'census_MAE',True,2)} & {cell(t,'gap_AUC_admin_in_unenumerated')}\\\\")
        for col,sk in [('cov_AUC','Cov'),('census_MAE','Mae'),('gap_AUC_admin_in_unenumerated','Gap')]:
            mac(f"At{b.replace('_','').replace('2','two').capitalize()}{sk}",f"{t[col]:.3f}" if sk!='Mae' else f"{t[col]:.2f}")
    for a,k in [('twopart_attsage_S2','Attsage'),('twopart_transconv_S2','Trans'),('twopart_sage_datt_S2','Datt'),('twopart_gatv2_S2','Gatv'),('onepart_transconv','TransOne'),('onepart_attsage','AttsageOne')]:
        for met,sk,nd in [('coverage_AUC','Cov',3),('census_MAE','Mae',2),('gap_AUC','Gap',3)]:
            r=AP[(AP['first']==a)&(AP.metric==met)].iloc[0]; mac(f'Ap{k}{sk}',pm(r['diff'],nd)); mac(f'Ap{k}{sk}CI',pmci(r.ci_lo,r.ci_hi,nd))
    DA=pd.read_csv(f'{RV}/attention_diag_attsage.csv'); DD=pd.read_csv(f'{RV}/attention_diag_sage_datt.csv')
    da=DA[DA.scope=='all receivers']; dd=DD[DD.scope=='all receivers'].iloc[0]
    mac('DiagAttMaxLo',f"{da.mean_max_weight.min():.2f}"); mac('DiagAttMaxHi',f"{da.mean_max_weight.max():.2f}")
    mac('DiagAttEnum',f"{da.rel_att_enumerated_nbr.mean():.2f}"); mac('DiagAttUnenum',f"{da.rel_att_unenumerated_nbr.mean():.2f}")
    mac('DiagDattEnum',f"{dd.rel_att_enumerated_nbr:.2f}"); mac('DiagDattUnenum',f"{dd.rel_att_unenumerated_nbr:.2f}"); mac('DiagDattRho',f"{dd.spearman_relatt_vs_nbr_loglight:.2f}")
    mac('DiagDattMax',f"{dd.mean_max_weight:.2f}")
    sys.path.insert(0,ROOT+'/revision/analysis')  # uniform references
    _deg=np.bincount(__import__('lib_bb2').DST.numpy(),minlength=len(DIST)); mac('UnifNbrMax',f"{np.mean(1/_deg[_deg>=2]):.2f}")
    _nd=np.bincount(DIST); mac('UnifDistMax',f"{np.mean(1/_nd[DIST]):.2f}")
    t=open(f'{P}/tables/tab_backbones.tex').read()
    t=re.sub(r'\\midrule\n(\s*)\$\\gamma=0\.5\$', lambda m_: '\\midrule\n\\multicolumn{6}{@{}l}{\\emph{Attention variants (extension)}}\\\\\n'+'\n'.join(arows)+'\n\\midrule\n'+m_.group(1)+'$\\gamma=0.5$', t)
    t=t.replace("Lower block: the two-part S2 model","Middle block: attention variants of the message-passing operator. Lower block: the two-part S2 model")
    open(f'{P}/tables/tab_backbones.tex','w').write(t)
