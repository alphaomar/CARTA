#!/bin/bash
# Revision-1/2 experiments: two-part models, backbones, sensitivity, attention, gap scorers, paired tests.
# Needs the round-2 pipeline outputs (scripts/run_round2_pipeline.sh) first.
set -e
cd "$(dirname "$0")/.."
mkdir -p revision/outputs
P="python3 -W ignore"
$P scripts/12_two_part.py 5
$P scripts/13_eval_two_part.py
for p in s1fix backbones sens attention; do SEED=8000 $P revision/analysis/train_variants.py $p; done
$P scripts/13_eval_two_part.py revision/outputs/tv_s1fix_preds.csv revision/outputs/tv_s1fix_eval.csv
$P scripts/13_eval_two_part.py revision/outputs/tv_backbones_preds.csv revision/outputs/tv_backbones_eval.csv
$P scripts/13_eval_two_part.py revision/outputs/tv_sens_preds.csv revision/outputs/tv_sens_eval.csv
$P revision/analysis/eval_generic.py revision/outputs/tv_attention_preds.csv revision/outputs/tv_attention_eval_v3.csv
$P revision/analysis/eval_v3.py
$P revision/analysis/r1_6_paired.py
$P revision/analysis/r1_3b_gap_extra.py
echo done
