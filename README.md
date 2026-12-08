<h1 align="center">CARTA</h1>
<p align="center"><b>Coverage-Aware Register Totals Allocation</b><br>
Graph neural allocation of district business register totals to wards, trained on aggregates only</p>

<p align="center">
<a href="https://github.com/alphaomar/CARTA/actions/workflows/tests.yml"><img src="https://github.com/alphaomar/CARTA/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="python">
<img src="https://img.shields.io/badge/PyTorch-CPU-ee4c2c" alt="pytorch">
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-green" alt="licence"></a>
</p>

Statistics offices often publish business register counts only for districts, while planning needs them for wards, and
register censuses miss some wards altogether. **CARTA** learns ward-level register structure from district totals and
open satellite data, **without any ward labels**, and returns three things for every ward:

1. **an allocated register count** that adds up exactly to the published district total;
2. **a coverage probability**: how likely it is that the census enumerated the ward;
3. **a ranked list of unenumerated wards** where businesses probably exist (candidates for the next register update).

This repository accompanies the paper *CARTA: Coverage-aware graph neural allocation of district business register
totals to wards* (Leigh, Fofanah and Dahri; under review at *Expert Systems with Applications*).

<p align="center"><img src="docs/carta_architecture.png" width="900" alt="CARTA architecture"></p>

## How it works
A message-passing encoder over the ward contiguity graph feeds two output heads that form a hurdle model:
coverage $\pi_i$ (did the census enumerate ward $i$?) and intensity $\mu_i$ (how many records if it did), with
$\lambda_i=\pi_i\mu_i$. Two parameter-free layers connect the network to the published statistics:

| Layer | Training | Inference |
|---|---|---|
| **Sum pooling** | $\Lambda_d=\sum_{i\in d}\lambda_i$ and $\Pi_d=\sum_{i\in d}\pi_i$ are fitted to the district totals $T_d$ and the number of enumerated wards $K_d$ with Poisson losses | — |
| **Allocation** | — | $\hat y_i = T_d\,\mathrm{softmax}(\log\lambda)_i$, so $\sum_{i\in d}\hat y_i=T_d$ exactly |

Two settings: **S2** uses $T_d$ and $K_d$; **S1** uses the published totals $T_d$ only.

## Results on Tanzania's 2023/24 Statistical Business Register
Region-grouped 5-fold cross-validation over 2,938 wards in 142 districts; five-seed ensembles; 95% intervals from
1,000 region-block bootstrap draws (full tables in the paper and in [`paper_experiments/results`](paper_experiments/results)).

| Model | Coverage AUC ↑ | Ward MAE ↓ | Gap AUC ↑ |
|---|---|---|---|
| Satellite rule $\sqrt{\text{lights}\times\text{buildings}}$ | 0.701 | 34.56 | 0.644 |
| CARTA-S1 (district totals) | 0.782 | 30.59 (−12%) | 0.741 |
| **CARTA-S2 (totals + coverage counts)** | **0.928** | **29.24 (−15%)** | **0.868** |
| *Reference: CARTA trained on ward labels* | *0.934* | *25.63* | *0.959* |

The S2 gain needs both the coverage counts and the graph network: a log-linear model trained with the same counts reaches
a coverage AUC of 0.720. Where ward-linked records exist, a model trained on them is better at counts and at finding missed wards;
CARTA is for users who hold only aggregates.

**Against recent methods** (same folds, seeds and protocol, no tuning; Section 7.5 and Table 7 of the paper;
[`r4_eval_recent.csv`](paper_experiments/results/revision4/r4_eval_recent.csv)):

| Model (setting S2) | Coverage AUC ↑ | Ward MAE ↓ | Gap AUC ↑ |
|---|---|---|---|
| **CARTA-S2** | **0.928** | **29.24** | 0.868 |
| GraphGPS, linear attention (Rampášek et al., 2022) | 0.903 | 31.21 | 0.839 |
| SGFormer (Wu et al., 2023) | 0.926 | 32.15 | 0.878 |
| NAGphormer (Chen et al., 2023) | 0.906 | 33.02 | 0.753 |
| PE-GNN (Klemmer et al., 2023) | 0.936 | 28.96 | 0.879 |
| Instance-level loss (Javanmard et al., 2024) | 0.899 | 39.46 | 0.705 |
| EasyLLP (Busa-Fekete et al., 2023) | 0.909 | 30.51 | 0.866 |

No alternative is significantly better than CARTA-S2 on any task (paired 95% region-block intervals). PE-GNN, which adds
a coordinate embedding to CARTA's own encoder, is slightly ahead on point estimates, but none of its differences is significant.

See the paper for robustness checks, permutation tests and limits of use.

## Installation
```bash
git clone https://github.com/alphaomar/CARTA.git
cd CARTA
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your usual PyTorch build
pip install -e ".[dev]"
```

## Quick start (no data access needed)
```bash
python -m carta demo        # simulated register: trains CARTA-S1 and CARTA-S2 and compares them with the rule
pytest                      # unit and end-to-end tests
```
```python
from carta import make_synthetic, Config, cross_validate, scores, as_prediction, rule_prediction

data = make_synthetic(seed=0)                                   # or load_tanzania('data') with NBS access
out = cross_validate(data, Config(setting='S2'), seeds=(0, 1, 2))
print(scores(data, **as_prediction(out)))                       # coverage AUC, MAE, gap AUC
print(scores(data, **rule_prediction(data)))
```
The simulated register only checks that the code runs and recovers a known mechanism; it says nothing about
performance on real registers.

## Using your own register
CARTA needs, for each small area: a feature vector, a contiguity graph, the parent district, and (for training) the
district totals; optionally the number of enumerated small areas per district. Build a `carta.WardData` with these
arrays and call `carta.cross_validate` or `carta.fit`. Uncertainty intervals: `carta.intervals` (Mondrian split-conformal,
calibrated on ward labels from a sample of districts).

## Data
| | In this repository | Source |
|---|---|---|
| Satellite and settlement features, 3,663 wards | ✅ [`data/ward_features.csv`](data/ward_features.csv) | VIIRS, Open Buildings, GHSL, WSF |
| Ward contiguity graph | ✅ [`data/ward_edges.csv`](data/ward_edges.csv) | GADM 4.1 |
| Register counts and anything derived from them | ❌ licensed | [NBS Tanzania microdata catalogue](https://microdata.nbs.go.tz/index.php/catalog/46) |

The 2023/24 Statistical Business Register microdata belong to the National Bureau of Statistics of Tanzania and may
not be redistributed. With access, follow [`data/nbs/README.md`](data/nbs/README.md), then
```bash
python -m carta reproduce   # Table 3 of the paper (about 10 minutes on a laptop CPU)
python -m carta predict --setting S2 --out ward_estimates.csv
```

## Repository layout
```
carta/                 the package: data, model, training, allocation, evaluation, conformal intervals, CLI
tests/                 unit and end-to-end tests (run in CI on every push)
data/                  public features and graph; data/nbs/ for your licensed files (git-ignored)
paper_experiments/     the exact scripts behind every table and figure of the paper (see its README)
docs/                  figures
```

## Citation
If you use CARTA, please cite the paper (see [`CITATION.cff`](CITATION.cff)):
```bibtex
@article{leigh2026carta,
  title   = {{CARTA}: Coverage-aware graph neural allocation of district business register totals to wards},
  author  = {Leigh, Alpha Omar and Fofanah, Abdul Joseph and Dahri, Fida Hussain},
  journal = {Expert Systems with Applications},
  note    = {Under review},
  year    = {2026}
}
```

## Licence
Code: MIT. Data in `data/` are derived from third-party products with their own terms; see [`data/README.md`](data/README.md).
