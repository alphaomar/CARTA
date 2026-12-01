# Data in this repository

Unit: 3,663 mainland Tanzanian wards of GADM 4.1 (level 3, 2012 vintage). Rows are keyed by the GADM codes `GID_3` (ward), `GID_2` (district) and `GID_1` (region).
No business register (NBS) information is in this folder; see `nbs/README.md`.

## `ward_features.csv`
All features are ward totals of open satellite products, computed with zonal statistics over GADM 4.1 ward polygons.

| Column | Meaning | Source |
|---|---|---|
| `GID_1`, `NAME_1`, `GID_2`, `NAME_2`, `GID_3`, `NAME_3` | region, district and ward codes and names | GADM 4.1 |
| `viirs23`, `viirs13` | sum of masked VIIRS night-time radiance, 2023 and 2013 | VIIRS annual nighttime lights (Elvidge et al., 2021) |
| `litpix23`, `npix` | number of lit pixels in 2023; number of pixels in the ward | VIIRS |
| `bld_t30_23`, `bld_t50_23`, `bld_t70_23` | building presence above confidence 0.3 / 0.5 / 0.7, 2023 | Open Buildings 2.5D temporal (Sirko et al., 2023) |
| `bld_t50_16` | building presence above 0.5, 2016 | Open Buildings 2.5D temporal |
| `ghsl20`, `ghsl00`, `ghsl20_nres` | built-up surface 2020 and 2000; non-residential built-up surface 2020 | GHSL Data Package 2023 (JRC) |
| `wsf15`, `wsf00` | settlement extent 2015 and 2000 | World Settlement Footprint evolution (Marconcini et al.) |
| `area_km2`, `deg`, `cx`, `cy` | ward area, number of contiguous neighbours, centroid longitude and latitude | GADM 4.1 geometry |
| `log_<x>` | `log(1 + max(x, 0))` of the column above | derived |
| `g_viirs`, `g_bld`, `g_ghsl`, `g_wsf` | growth: difference of the log columns between the two years | derived |
| `dens_bld`, `log_dens_bld` | building presence per km², and its log | derived |

## `ward_edges.csv`
Undirected ward contiguity graph (`a`, `b` = `GID_3` of two wards that share a boundary), 5,362 edges.

## Terms of use of the sources
- GADM: boundaries are not redistributed here; download GADM 4.1 from https://gadm.org to map the results. GADM codes and names are used only as keys.
- VIIRS, Open Buildings, GHSL and WSF are open data; cite the original products (references in the paper) when you use these features.
