# ShadeWalk LA

Heat- and shade-aware walking routes for Los Angeles (CSCI-461 project).
At request time the system reads the **current LA time from the system clock** and
recommends the route for that hour. Outside the daytime window (08:00–19:00) it returns
the shortest route, since night-time safety scoring is future work.

## Pipeline

| Step | Code | What it does |
|---|---|---|
| 1. Data | `shadewalk/ecostress.py`, `landcover.py`, `dataset.py` | Daytime ECOSTRESS LST pixels (cloud/QC/water masked, K → °C) joined with NLCD canopy % and impervious % |
| 2. Model | `shadewalk/model.py` | Random Forest regression of LST from `lat, lon, canopy_pct, impervious_pct, hour`; linear-regression baseline; spatial block train/test split; RMSE / MAE / R² |
| 3. Routes | `shadewalk/routing.py` | openrouteservice `foot-walking` alternative routes (+ optional side-point routes), sampled every 50 m |
| 4. Rank | `shadewalk/scoring.py`, `recommend.py` | Detour filter (≤ 1.3× shortest), score = a·heat + b·(no shade) + c·distance, keep shortest unless ≥ 1 °C cooler |

All thresholds and weights live in `config.yaml`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env         # then paste your key into .env (free: https://openrouteservice.org/dev/#/signup)
```

## Data

Put files here (paths are set in `config.yaml`):

```
data/raw/ecostress/   all downloaded ECOv002_L2T_LSTE_*.tif files (subfolders are fine)
data/raw/nlcd/canopy.tif       USFS Tree Canopy Cover (NLCD), CONUS or clipped to LA
data/raw/nlcd/impervious.tif   NLCD Impervious Surface, CONUS or clipped to LA
```

- ECOSTRESS: Earthdata Search → `ECO_L2T_LSTE v002`, LA box, summer dates, Day filter.
  Only the `LST`, `QC`, `cloud`, `water` layers are read; others are ignored.
- NLCD canopy and impervious: https://www.mrlc.gov/data. Any CRS works; points are reprojected.
  Clipping to LA first makes sampling much faster.

## Run

```bash
# one-off data preparation
python -m scripts.clip_rasters       # CONUS impervious raster -> LA-only copy
python -m scripts.build_features     # neighbourhood means, coast distance, DEM mosaic

# main pipeline
python -m scripts.build_dataset      # -> data/processed/training.csv + reports/tables/data_funnel.csv
python -m scripts.train              # -> models/rf_lst.joblib, models/metrics.json

# experiments behind the report
python -m scripts.experiments        # model x target x split grid -> reports/tables/
python -m scripts.robustness         # LODO, nested CV, ablation, ranking check
python -m scripts.evaluate_routes --pairs 100 --sleep 8   # add --offline to re-score the cache
python -m scripts.make_figures       # -> reports/figures/

# ad-hoc recommendation
python -m scripts.recommend --start "34.0224,-118.2851" --end "34.0522,-118.2437"
python -m scripts.recommend --start "USC Village" --end "Grand Park Los Angeles"

python -m pytest -q                  # end-to-end test on synthetic rasters, no API key needed
```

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
- **ORS alternatives.** Only allowed for 2-point requests; short trips may return just one route. The side-point routes in `via_offsets` add variety.
- **Hour range.** The model only sees the hours present in the downloaded granules; check the `hour` column in `training.csv`.
