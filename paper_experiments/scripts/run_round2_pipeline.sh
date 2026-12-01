#!/bin/sh
# Re-runs every experiment after restricting training to districts with trustworthy totals (DIST_OK).
set -e
cd "$(dirname "$0")/.."
P="python3 -W ignore"
$P scripts/04_round2_main.py 5            > outputs/04_main.log 2>&1
$P scripts/07_round2_bootstrap.py         > outputs/07.log 2>&1
$P scripts/11_coverage_subset.py          > outputs/11.log 2>&1
for m in agg_gnn_s agg_gnn_hier_multitask_s rule_sqrt; do $P scripts/06_conformal.py outputs/04_main_preds_all.csv $m 0.1 > outputs/06_$m.log 2>&1; done
$P scripts/12_two_part.py 5               > outputs/12.log 2>&1
$P scripts/13_eval_two_part.py            > outputs/13.log 2>&1
$P scripts/16_supervised_coverage_reference.py > outputs/16.log 2>&1
$P scripts/08_registration_case.py 5      > outputs/08.log 2>&1
$P scripts/09_degradation.py 3            > outputs/09.log 2>&1
$P scripts/05_scarcity_granularity.py 3 agg_poisson_linear,agg_gnn_hier,agg_gnn_hier_multitask > outputs/05.log 2>&1
$P scripts/10_figures.py Arusha           > outputs/10.log 2>&1
$P scripts/14_fig_two_part.py Mwanza      > outputs/14.log 2>&1
$P scripts/15_paper_tables.py             > outputs/15.log 2>&1
echo ALLDONE > outputs/run_all.done
