#!/usr/bin/env bash
# Round 4: CARTA-S2 against recent graph encoders (GraphGPS, SGFormer, NAGphormer, PE-GNN) and recent
# losses for learning from aggregates (instance-level, EasyLLP); Table 7 / Section 7.5 of the paper.
# Needs the prepared NBS data (see ../../README.md). Run from paper_experiments/ or set CARTA_ROOT.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p revision4/outputs/logs
export SEED=8000
python3 -W ignore revision3/analysis/r4_train.py recent  | tee revision4/outputs/logs/S.2-recent_run.stdout.txt   # ~25 min on CPU
python3 -W ignore revision3/analysis/r4_train.py gpsfull | tee revision4/outputs/logs/S.2-gpsfull_run.stdout.txt  # one seed, ~40 min on CPU
python3 -W ignore revision3/analysis/r4_eval.py      # paired region-block bootstrap, ~14 min
python3 revision3/analysis/r4_tables.py              # paper/tables/tab_recent.tex and paper/numbers_r4.tex
