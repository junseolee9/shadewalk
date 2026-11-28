# Feature-group ablation (strict split)

Protocol: `scripts/feature_ablation.py`. 59,954-row granule-stratified subsample of the rebuilt `training.csv`, 3-fold spatial (0.05° blocks) + temporal (held-out dates) split, target ΔLST, seed from `config.yaml`. RF = shipped hyperparameters (100 trees, max_depth 20, min_samples_leaf 50, max_features 0.6). Pairwise accuracy and Spearman are computed within each held-out scene; LODO = leave-one-date-out mean R².

**Baseline note.** The NLCD canopy raster could not be re-obtained in the exact release used for the preliminary report, so the base row here (not the report's 0.348 / 72.7 %) is the reference for every comparison below. ECOSTRESS inputs reproduce the report exactly.

## Random forest

| configuration | strict R² | RMSE °C | MAE °C | median Spearman | pairwise acc | Δ pairwise vs base | LODO R² | random-split R² |
|---|---|---|---|---|---|---|---|---|
| base | 0.317 ± 0.032 | 3.68 | 2.71 | 0.610 | 71.3 % | +0.0 pp | 0.390 | 0.509 |
| base + airtemp | 0.192 ± 0.146 | 3.98 | 2.92 | 0.592 | 71.6 % | +0.2 pp | 0.347 | 0.557 |
| base + canopy_hr | 0.315 ± 0.032 | 3.69 | 2.71 | 0.602 | 71.4 % | +0.0 pp | 0.390 | 0.503 |
| base + landcover | 0.312 ± 0.031 | 3.69 | 2.72 | 0.603 | 71.2 % | -0.1 pp | 0.390 | 0.505 |
| base + buildings | 0.319 ± 0.036 | 3.67 | 2.70 | 0.613 | 71.5 % | +0.2 pp | 0.387 | 0.509 |
| base + solar | 0.276 ± 0.077 | 3.78 | 2.77 | 0.599 | 71.3 % | -0.0 pp | 0.384 | 0.540 |
| base + airtemp_x | 0.332 ± 0.039 | 3.64 | 2.68 | 0.604 | 71.7 % | +0.4 pp | 0.411 | 0.509 |
| base + terrain | 0.374 ± 0.034 | 3.52 | 2.56 | 0.727 | 74.7 % | +3.4 pp | 0.459 | 0.542 |
| base + buildings + airtemp_x | 0.334 ± 0.040 | 3.63 | 2.68 | 0.603 | 71.8 % | +0.4 pp | 0.412 | 0.505 |
| base + buildings + airtemp_x + terrain | 0.386 ± 0.034 | 3.49 | 2.54 | 0.708 | 74.9 % | +3.6 pp | 0.470 | 0.548 |
| base + solar - hour | 0.254 ± 0.101 | 3.83 | 2.80 | 0.579 | 70.7 % | -0.6 pp | 0.386 | 0.538 |
| base + spatial groups | 0.315 ± 0.037 | 3.68 | 2.71 | 0.607 | 71.5 % | +0.1 pp | 0.389 | 0.502 |
| all groups | 0.172 ± 0.179 | 4.02 | 2.94 | 0.569 | 71.0 % | -0.4 pp | 0.365 | 0.557 |
| all groups - lat/lon | 0.103 ± 0.186 | 4.18 | 3.09 | 0.513 | 69.8 % | -1.5 pp | 0.269 | 0.516 |

## Linear regression

| configuration | strict R² | RMSE °C | median Spearman | pairwise acc | LODO R² |
|---|---|---|---|---|---|
| base | 0.244 ± 0.021 | 3.87 | 0.522 | 69.4 % | 0.289 |
| base + airtemp | 0.201 ± 0.085 | 3.97 | 0.515 | 69.6 % | 0.269 |
| base + canopy_hr | 0.246 ± 0.020 | 3.86 | 0.518 | 69.4 % | 0.288 |
| base + landcover | 0.244 ± 0.025 | 3.87 | 0.525 | 69.4 % | 0.294 |
| base + buildings | 0.246 ± 0.020 | 3.86 | 0.522 | 69.4 % | 0.289 |
| base + solar | 0.237 ± 0.027 | 3.89 | 0.522 | 69.4 % | 0.289 |
| base + airtemp_x | 0.264 ± 0.007 | 3.82 | 0.553 | 69.5 % | 0.313 |
| base + terrain | 0.310 ± 0.020 | 3.70 | 0.665 | 73.1 % | 0.381 |
| base + buildings + airtemp_x | 0.266 ± 0.007 | 3.81 | 0.558 | 69.5 % | 0.312 |
| base + buildings + airtemp_x + terrain | 0.324 ± 0.007 | 3.66 | 0.662 | 73.1 % | 0.394 |
| base + solar - hour | 0.242 ± 0.023 | 3.87 | 0.523 | 69.4 % | 0.289 |
| base + spatial groups | 0.247 ± 0.025 | 3.86 | 0.527 | 69.5 % | 0.293 |
| all groups | 0.169 ± 0.117 | 4.04 | 0.547 | 69.7 % | 0.257 |
| all groups - lat/lon | 0.102 ± 0.168 | 4.19 | 0.520 | 69.6 % | 0.195 |

## Urban-only diagnostic (held-out rows with NLCD impervious_100m ≥ 20 %)

Same models and folds as above; predictions re-scored on the 27% of rows that are urban, since routes run through the city while about half the training pixels are in the San Gabriel Mountains. Scenes need ≥ 100 urban held-out pixels to count. Diagnostic only; the official numbers are the tables above.

| configuration | model | urban R² | urban median Spearman | urban pairwise acc | Δ pairwise vs base | scenes |
|---|---|---|---|---|---|---|
| base | RF | 0.239 | 0.644 | 71.7 % | +0.0 pp | 24 |
| base + airtemp | RF | -0.089 | 0.612 | 69.4 % | -2.4 pp | 24 |
| base + canopy_hr | RF | 0.237 | 0.645 | 71.8 % | +0.0 pp | 24 |
| base + landcover | RF | 0.241 | 0.663 | 71.9 % | +0.1 pp | 24 |
| base + buildings | RF | 0.246 | 0.659 | 72.4 % | +0.6 pp | 24 |
| base + solar | RF | 0.082 | 0.621 | 69.4 % | -2.3 pp | 24 |
| base + airtemp_x | RF | 0.246 | 0.601 | 71.2 % | -0.5 pp | 24 |
| base + terrain | RF | 0.256 | 0.644 | 71.8 % | +0.1 pp | 24 |
| base + buildings + airtemp_x | RF | 0.254 | 0.636 | 71.7 % | -0.1 pp | 24 |
| base + buildings + airtemp_x + terrain | RF | 0.261 | 0.633 | 71.4 % | -0.3 pp | 24 |
| base + solar - hour | RF | -0.005 | 0.615 | 69.1 % | -2.7 pp | 24 |
| base + spatial groups | RF | 0.238 | 0.661 | 72.3 % | +0.5 pp | 24 |
| all groups | RF | -0.100 | 0.630 | 69.5 % | -2.2 pp | 24 |
| all groups - lat/lon | RF | -0.105 | 0.648 | 69.5 % | -2.2 pp | 24 |
| base | Linear | 0.134 | 0.519 | 66.7 % | +0.0 pp | 24 |
| base + airtemp | Linear | 0.165 | 0.503 | 66.7 % | +0.0 pp | 24 |
| base + canopy_hr | Linear | 0.138 | 0.519 | 66.9 % | +0.2 pp | 24 |
| base + landcover | Linear | 0.137 | 0.504 | 66.4 % | -0.3 pp | 24 |
| base + buildings | Linear | 0.144 | 0.526 | 67.0 % | +0.3 pp | 24 |
| base + solar | Linear | 0.148 | 0.520 | 66.7 % | +0.0 pp | 24 |
| base + airtemp_x | Linear | 0.202 | 0.576 | 67.5 % | +0.8 pp | 24 |
| base + terrain | Linear | 0.142 | 0.498 | 66.4 % | -0.3 pp | 24 |
| base + buildings + airtemp_x | Linear | 0.212 | 0.597 | 67.8 % | +1.1 pp | 24 |
| base + buildings + airtemp_x + terrain | Linear | 0.205 | 0.588 | 67.6 % | +0.9 pp | 24 |
| base + solar - hour | Linear | 0.139 | 0.519 | 66.7 % | +0.0 pp | 24 |
| base + spatial groups | Linear | 0.148 | 0.551 | 67.2 % | +0.5 pp | 24 |
| all groups | Linear | 0.149 | 0.507 | 67.2 % | +0.4 pp | 24 |
| all groups - lat/lon | Linear | 0.133 | 0.552 | 67.4 % | +0.7 pp | 24 |

## Which groups improved strict-split pairwise accuracy (RF, one group added to base)

Exact deltas (pp = percentage points). A gain only counts as an improvement if it is at least 0.2 pp, does not lower strict R², and the group is not leakage-flagged (next section).

- **airtemp**: leakage-flagged (helps the random split, hurts the strict one) — pairwise +0.25 pp, strict R² -0.125, urban-only pairwise -2.35 pp
- **canopy_hr**: no material change — pairwise +0.02 pp, strict R² -0.002, urban-only pairwise +0.03 pp
- **landcover**: no material change — pairwise -0.11 pp, strict R² -0.004, urban-only pairwise +0.13 pp
- **buildings**: no material change — pairwise +0.16 pp, strict R² +0.002, urban-only pairwise +0.62 pp
- **solar**: leakage-flagged (helps the random split, hurts the strict one) — pairwise -0.02 pp, strict R² -0.041, urban-only pairwise -2.30 pp
- **airtemp_x**: improved — pairwise +0.38 pp, strict R² +0.015, urban-only pairwise -0.54 pp
- **terrain**: improved — pairwise +3.42 pp, strict R² +0.058, urban-only pairwise +0.12 pp

**Is the best configuration's gain real?** Paired per-scene test of **base + buildings + airtemp_x + terrain** vs base (same held-out pixel pairs for both models): mean +3.59 pp, bootstrap 95 % CI [+2.45, +4.78] pp; better in 49 of 62 scenes. The interval excludes zero.

## Leakage / overfitting flags

A configuration is flagged when it raises random-split R² by more than 0.02 over base while raising strict R² by less than a third of that: it is then helping the model recognise scenes it has already seen, not generalise.

- **base + airtemp**: random-split R² +0.048 but strict R² -0.125, fold std 0.146 (base 0.032)
- **base + solar**: random-split R² +0.031 but strict R² -0.041, fold std 0.077 (base 0.032)
- **base + solar - hour**: random-split R² +0.029 but strict R² -0.063, fold std 0.101 (base 0.032)
- **all groups**: random-split R² +0.048 but strict R² -0.144, fold std 0.179 (base 0.032)

Configurations that lowered RF pairwise accuracy: base + solar - hour, all groups, all groups - lat/lon.

## Permutation importance — base + buildings + airtemp_x + terrain (RF, held-out strict folds)

Mean drop in R² when a column is shuffled, averaged over the 3 held-out folds.

| feature | importance | fold std |
|---|---|---|
| illum_excess | 0.1225 | 0.0138 |
| lat | 0.1059 | 0.0219 |
| lon | 0.0868 | 0.0175 |
| canopy_100m | 0.0861 | 0.0332 |
| elevation_m | 0.0436 | 0.0173 |
| canopy_x_shortwave | 0.0339 | 0.0025 |
| impervious_x_airtemp | 0.0323 | 0.0239 |
| hour | 0.0227 | 0.0231 |
| canopy_x_airtemp | 0.0220 | 0.0079 |
| impervious_x_shortwave | 0.0199 | 0.0076 |
| illum_cos | 0.0105 | 0.0029 |
| eastness | 0.0050 | 0.0029 |
| bld_cover_100m | 0.0030 | 0.0019 |
| impervious_100m | 0.0023 | 0.0002 |
| bld_count_100m | 0.0022 | 0.0013 |
| tpi_2km | 0.0015 | 0.0005 |
| bld_height_100m | 0.0015 | 0.0006 |
| slope_deg | 0.0012 | 0.0005 |
| northness | 0.0007 | 0.0003 |
| tpi_500m | 0.0002 | 0.0002 |

Per-feature NaN rate, range and correlation with ΔLST: `results/feature_stats.csv`.
