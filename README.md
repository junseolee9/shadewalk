# ShadeWalk LA

Heat- and shade-aware walking routes for Los Angeles (CSCI-461 project).
At request time the system reads the **current LA time from the system clock** and
recommends the route for that hour. Outside the daytime window (08:00–19:00) it returns
the shortest route, since night-time safety scoring is future work.

## Pipeline

| Step | Code | What it does |
|---|---|---|
| 1. Data | `shadewalk/ecostress.py`, `landcover.py`, `features.py`, `dataset.py` | Daytime ECOSTRESS LST pixels (cloud / water / QC / `LST_err` / robust-MAD masked, K → °C) joined with NLCD canopy and impervious, plus derived 100 m neighbourhood means, elevation and coast distance |
| 2. Target | `shadewalk/dataset.py` | Two targets: absolute `lst_c`, and the **within-scene anomaly** `dlst_c = lst_c − scene_mean_c`. The anomaly is what ships — three quarters of the LST variance is between scenes, which a router never compares |
| 3. Model | `shadewalk/model.py` | Random forest on `lat, lon, canopy_100m, impervious_100m, elevation_m, hour`; linear baseline; four CV designs, of which **spatial + temporal** (unseen blocks *and* unseen dates) is the one reported |
| 4. Routes | `shadewalk/routing.py` | `foot-walking` alternative routes plus perpendicular side-point routes, de-duplicated at 90 % overlap, capped at `routing.max_candidates`, sampled every 50 m |
| 5. Rank | `shadewalk/scoring.py`, `recommend.py` | score = −a·cooling/H − b·canopy gain/S + c·extra length/D, each measured against the trip's shortest route and divided by a scale fixed across trips (`scoring.scales`), so a weight is an exchange rate. No hard filters by default; `--filtered` re-applies the earlier filters (≤ 1.3× detour, ≥ 1 °C cooling, per-trip min–max) and `--per-trip` only the old normalisation, writing `*_filtered` / `*_pertrip` tables |

All thresholds, weights and the feature list live in `config.yaml`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env         # then paste your keys into .env
```

Two directions providers are supported, each with its own daily quota:

- `ORS_API_KEY` — openrouteservice (free: https://openrouteservice.org/dev/#/signup).
  Also the only geocoder, used for place-name lookups and for the venue study.
- `FREEROUTE_API_KEY` — freeroute.org, used as a second quota. Optional; everything runs
  on ORS alone with `--provider ors`.

No key is needed for `--offline` runs, for the model experiments, or for the
observed-LST comparisons, which read the on-disk route cache.

## Data

Put files here (paths are set in `config.yaml`):

```
data/raw/ecostress/   all downloaded ECOv002_L2T_LSTE_*.tif files (subfolders are fine)
data/raw/nlcd/canopy.tif       USFS Tree Canopy Cover (NLCD), CONUS or clipped to LA
data/raw/nlcd/impervious.tif   NLCD Impervious Surface, CONUS or clipped to LA
```

- ECOSTRESS: Earthdata Search → `ECO_L2T_LSTE v002`, LA box, summer dates, Day filter.
  Six layers are read: `LST`, `QC`, `cloud`, `water`, `LST_err` and `height` (the last
  becomes the elevation mosaic, so no separate DEM download is needed).
- NLCD canopy and impervious: https://www.mrlc.gov/data. Any CRS works; points are
  reprojected. Clipping to LA first makes sampling much faster.

Generated artefacts, none of them in git:

```
data/processed/      derived rasters, training.csv, the pair lists
data/cache/routes/{provider}/{experiment}/pair_%04d.json    cached directions responses
models/              rf_lst.joblib, metrics.json
reports/tables/      every number quoted in the report
reports/figures/     every figure
```

The route cache is what makes the evaluations cheap: **a pair already in the cache costs
no API call**, so re-scoring under a different model, weighting or detour cap is free. The
cache key is the pair index alone, which is why each sampling design gets its own
directory — dropping one experiment's pairs into another's folder would replay the wrong
coordinates.

## Run

```bash
# one-off data preparation
python -m scripts.clip_rasters       # CONUS impervious raster -> LA-only copy
python -m scripts.build_features     # neighbourhood means, coast distance, DEM mosaic

# main pipeline
python -m scripts.build_dataset      # -> data/processed/training.csv + reports/tables/data_funnel.csv
python -m scripts.train              # -> models/rf_lst.joblib, models/metrics.json

# model experiments (no API key needed)
python -m scripts.experiments        # target x split x model grid
python -m scripts.robustness         # leave-one-date-out, nested CV, ablation, ranking check
python -m scripts.dynamic_features   # do time-of-year and air temperature help? (fetches ERA5 once, then cached)
python -m scripts.paper_checks       # variance decomposition, correlations, shadow ablation

# route evaluation (first run spends API calls, later runs replay the cache)
python -m scripts.evaluate_routes --provider freeroute --pairs 60            # canopy-stratified
python -m scripts.evaluate_routes --provider freeroute --cross --pairs 20    # low <-> high canopy pairs
python -m scripts.evaluate_routes --provider freeroute --pairs 60 --offline  # re-score, zero calls
python -m scripts.evaluate_fixed_pairs --provider ors                        # ten USC addresses -> one building
python -m scripts.venues --origins 2 --addresses 100 --candidates 8          # LA28 venues + sampled origins
python -m scripts.venues --offline                                           # re-score cached venue trips, no key
python -m scripts.venues --min-trips-per-venue 5                             # top up thin venues (API calls)

# evaluation against the satellite itself (offline: granules + route cache)
python -m scripts.observed_vs_predicted              # predicted vs observed route rankings, June-July,
                                                     # stratified + cross + venue trips
python -m scripts.observed_vs_predicted --months 6 7 8 --modes stratified cross   # the earlier (pre-review) run
python -m scripts.venue_exposure                     # venue routes on observed June-July LST: route
                                                     # exposure, hotspots, intervention priority, sampling
python -m scripts.date_aware --stage all             # per-date benchmark, ceiling, date-aware variants
python -m scripts.coolest_routes --stage graphs      # OSM walk network per cached trip (Overpass, no key)
python -m scripts.coolest_routes --stage score       # coolest possible route on observed June-July LST,
                                                     # ORS sample vs graph optimum, fixed-scale weights

python -m scripts.make_figures                 # all figures
python -m scripts.make_figures --only per_date # just one, without reloading the training table

# ad-hoc recommendation
python -m scripts.recommend --start "34.0224,-118.2851" --end "34.0522,-118.2437"
python -m scripts.recommend --start "USC Village" --end "Grand Park Los Angeles"

python -m pytest -q                  # end-to-end test on synthetic rasters, no API key needed
```

Route filters are off by default (`scoring.max_detour` / `min_cooling_c` are `null`). The
earlier results used a 1.3× detour cap and a 1 °C minimum cooling; those settings live in
`scoring_filtered`, and `evaluate_routes`, `venues` and `evaluate_fixed_pairs` apply them with
`--filtered`, writing `route_eval_filtered.csv` etc. next to the unfiltered tables. The
`*_filtered` files currently in `reports/tables` are the results from before the change.

`evaluate_routes` flags: `--provider {ors,freeroute}`, `--cross` and `--uniform` select the
sampling design (each with its own cache directory and pair list), `--offline` forbids API
calls, `--sleep` sets the delay between calls. A 403/429 aborts the run and keeps the cache
intact, so re-running the same command after the quota resets resumes where it stopped.

### Extra feature groups (branch `feature/more-features`)

Groups are toggled with `features.groups` in `config.yaml` (`base`, `airtemp`, `canopy_hr`,
`landcover`, `buildings`, `solar`); every column is a function of lon/lat/overpass time plus
static rasters or weather, never of LST. Columns are joined onto `training.csv`, so rows,
target, split and seeds are unchanged.

```bash
python -m scripts.fetch_layers lariac      # LA County 2024 canopy + 2017 land cover -> 10 m (~1.5 h, resumable)
python -m scripts.fetch_layers buildings   # LA County 2020 building outlines -> 10 m (~5 min)
python -m scripts.fetch_layers openmeteo   # ERA5 hourly weather, cached in data/cache/openmeteo
python -m scripts.add_features --build-rasters   # -> data/processed/training_features.csv, results/feature_stats.csv
python -m scripts.feature_ablation         # -> results/feature_ablation.{csv,md}  (--reuse keeps finished rows)
python -m scripts.train --groups base buildings airtemp_x terrain --v2   # -> models/rf_v2.joblib, models/metrics_v2.json
```

Result (`results/feature_ablation.md`): raw weather and sun position leak scene identity and
hurt the strict split; the new spatial groups alone are within noise. The `airtemp_x`
interactions (canopy / impervious x air temperature and shortwave radiation) are the first
real gain: base + buildings + airtemp_x raises strict R2 0.317 -> 0.334 and pairwise accuracy
+0.46 pp (paired 95 % CI +0.11 to +0.81 pp), with no rise in random-split R2. The `terrain`
group (sun incidence on the 70 m slope at the overpass, plus slope / aspect / topographic
position) is the largest gain: base + buildings + airtemp_x + terrain reaches strict R2 0.386
and pairwise accuracy 74.9 % (+3.6 pp, 95 % CI +2.5 to +4.8). Both gains come from outside the
city; urban-only ranking is unchanged. At routing time the weather inputs would come from
Open-Meteo's forecast endpoint (not yet wired in).

## Things to verify with the real files

- **QC bits.** `keep_qc_values: [0, 1]` keeps bits 0–1 = best/nominal. Confirm against the ECOSTRESS L2 user guide.
- **LST units.** v002 tiles are expected as float32 Kelvin; integer-scaled files are handled with the 0.02 scale factor.
- **Alternatives.** Only allowed for 2-point requests; short trips may return just one route. The side-point routes in `via_offsets` add variety, at one API call per offset.
- **Hour range, and the date/hour confound.** The model only sees the hours present in the downloaded granules, and in this dataset each date carries exactly one overpass — so `hour` behaves partly as a scene identifier. `scripts/date_aware.py` measures what that costs.
