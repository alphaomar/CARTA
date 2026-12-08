# Paper experiments

The exact scripts that produced every number, table and figure in the paper, kept as they were run so the results
reproduce to the printed digit. For new work, use the `carta` package instead; it implements the same model
(`python -m carta reproduce` gives Table 3).

All scripts need the licensed NBS files (see `../data/nbs/README.md`). First assemble the inputs:
```bash
python3 paper_experiments/prepare_data.py        # writes paper_experiments/outputs/wards.csv, edges.csv, ...
```

| Stage | Run | Produces (paper) |
|---|---|---|
| Main pipeline | `scripts/run_round2_pipeline.sh` | baselines and ablations (Table 5), supervision curves (Fig. 5), registration case (Table 10), maps (Fig. 4) |
| Two-part CARTA, backbones, attention | `revision/run_revision1.sh` | Table 3, Table 6, gap-scorer selection, theory checks (Table 11) |
| Revision 3 | `revision3/analysis/run_chain.sh` | Table 4 (K_d baselines, supervised references), Table 7 (robustness), Table 8 (fold partitions, linkage thresholds), Table 9 (conformal), permutation tests |
| Revision 4 (recent methods) | `revision3/analysis/run_r4.sh` | Table 7 (GraphGPS, SGFormer, NAGphormer, PE-GNN, instance-level loss, EasyLLP) |
| Figures | `revision3/analysis/fig_supervision_r3.py`, `fig_forest_r3.py`, `fig_map_r4.py` | Fig. 5, Fig. S1, Fig. 4 (the map needs GADM 4.1 ward polygons: set `GADM_GPKG`) |
| Paper tables | `scripts/15_paper_tables.py`, `revision3/analysis/r3_tables.py`, `revision3/analysis/r4_tables.py` | LaTeX tables and number macros |

`results/` holds the summary metrics these scripts wrote for the paper (no ward-level rows), so the tables can be
checked without data access:
- `results/main/`: main pipeline;
- `results/revision1/`: two-part models, backbones, attention, sensitivity;
- `results/revision3/`: round-3 evaluations, conformal intervals and permutation tests;
- `results/revision4/`: comparison with recent graph encoders and losses (paired intervals against CARTA-S2 and the rule).

Conventions: seeds 8000–8004 for training, 2026 for bootstrap and permutation draws; region-grouped 5-fold
cross-validation (`GroupKFold` over regions); scoring on districts with at least 95% of records linked to wards.
Paths are relative to this folder; set `CARTA_ROOT` to run from elsewhere.
