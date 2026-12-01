# Licensed NBS data (not in this repository)

The 2023/24 Tanzania Statistical Business Register Census microdata (study `TZA-NBS-SBR-2023-24-v01`) belong to the
National Bureau of Statistics of Tanzania and the Office of the Chief Government Statistician. The licence does not allow
redistribution, so this repository contains **no register counts, coverage counts or outputs derived from them**.
Apply for access at https://microdata.nbs.go.tz/index.php/catalog/46.

With access, aggregate the establishment records to GADM 4.1 wards (the linkage is described in Section 6.1 of the paper
and implemented in `scripts/01_build_wards.py`) and place two files here:

## `ward_register_counts.csv` (one row per `GID_3`)
| Column | Meaning |
|---|---|
| `n` | all register records linked to the ward |
| `new_admin` | records that came from administrative sources (tax, licensing, employment registers), not the census |
| `registered`, `licensed`, `workers` | records reporting business registration / a licence; total workers |
| `registered_yes`, `unregistered`, `reg_not_applicable`, `reg_missing` | answers to the registration question (question 7) |
| `entry_2019_23`, `entry_valid` | establishments started 2019-2023; records with a valid start year |
| `sec_manuf`, `sec_trade`, `sec_accom`, `sec_services`, `sec_public_social`, `sec_other` | records by sector |
| `label_observed` | True if the ward has any linked record |

The paper's main results use only `n`, `new_admin` and the registration columns; the others feed secondary analyses. The script that aggregates the microdata to wards will be added to `scripts/` before release.

The census-enumerated target used in the paper is `n - new_admin`; a ward is "enumerated" when that is positive.

## `district_linkage_quality.csv` (one row per district)
| Column | Meaning |
|---|---|
| `gid_2` | GADM district code |
| `n_attr` | records attributed to the district |
| `n_linked` | of which linked to a ward |
| `linked_share` | `n_linked / n_attr`; districts with at least 0.95 are used for training and scoring |

Then run `python -m carta reproduce` (package) or `python3 paper_experiments/prepare_data.py` (paper scripts).
