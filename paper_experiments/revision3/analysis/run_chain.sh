#!/bin/bash
# Round-3 experiments (Tables 4, 7, 8, 9 and the permutation tests). Run from anywhere after prepare_data.py.
set -e
cd "$(dirname "$0")/../.."
mkdir -p revision3/outputs
for p in baseline linear supervised knoise partition robust linkage; do
  SEED=8000 python3 -W ignore revision3/analysis/r3_train.py $p > revision3/outputs/log_$p.txt 2>&1
done
for t in main knoise robust partition linkage; do python3 -W ignore revision3/analysis/r3_eval.py $t > revision3/outputs/eval_$t.txt 2>&1; done
python3 -W ignore revision3/analysis/r3_conformal.py > revision3/outputs/conformal.txt 2>&1
python3 -W ignore revision3/analysis/r3_perm.py > revision3/outputs/perm.txt 2>&1
echo done
