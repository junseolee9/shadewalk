"""Do time-varying features help? (reviewer question)

    python -m scripts.dynamic_features

Five of our six features (lat, lon, canopy_100m, impervious_100m, elevation_m) are
constant for a given location across every date and hour, while the label varies by both.
Only `hour` moves, and `hour` is near-unique per scene in our sample, so it behaves as a
scene identifier rather than as a diurnal variable. The model can therefore only learn a
*time-averaged* spatial pattern.

This script measures what time-varying inputs buy:
  doy      - day of year as sin/cos, i.e. where in the summer the scene sits
  air_t    - 2 m air temperature at the scene's own date and hour, from the ERA5 reanalysis
             served by the Open-Meteo archive API (free, no key, cached on disk)
  air_tmax - that day's maximum 2 m air temperature, the "daily temperature from a nearby
             station" the review asked for

Both targets are scored, because a scene-constant covariate can only help the absolute-LST
task: the within-scene anomaly has zero between-scene variance by construction, so any
variable that is constant inside a scene can enter only through an interaction.

Writes reports/tables/dynamic_features.csv and reports/tables/static_vs_dynamic.csv.
"""
import json
import logging
import urllib.request

import numpy as np
import pandas as pd

from shadewalk.config import load_config
from shadewalk.model import TARGETS, cross_validate, model_factories

log = logging.getLogger(__name__)

BASE = ["lat", "lon", "canopy_100m", "impervious_100m", "elevation_m", "hour"]
STATIC = ["lat", "lon", "canopy_100m", "impervious_100m", "elevation_m"]
ARCHIVE = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lon:.4f}"
           "&start_date={start}&end_date={end}&hourly=temperature_2m&daily=temperature_2m_max"
           "&timezone=America%2FLos_Angeles")


def air_temperature(cfg, dates, lat=34.05, lon=-118.25):
    """Hourly and daily-max 2 m air temperature over the dataset's date span, cached.

    One point near downtown LA stands in for a weather station: the basin is small compared
    with the synoptic systems that set the day's temperature level, which is the only thing
    this feature can contribute (see module docstring).
    """
    path = cfg.path("data", "dataset_csv").parent.parent / "raw" / "openmeteo_la.json"
    if path.exists():
        d = json.loads(path.read_text())
    else:
        url = ARCHIVE.format(lat=lat, lon=lon, start=min(dates), end=max(dates))
        log.info("fetching air temperature: %s", url)
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        path.write_text(json.dumps(d))
    hourly = pd.DataFrame({"t": pd.to_datetime(d["hourly"]["time"]),
                           "air_t": d["hourly"]["temperature_2m"]})
    hourly["date"] = hourly["t"].dt.strftime("%Y-%m-%d")
    hourly["hour"] = hourly["t"].dt.hour
    daily = pd.DataFrame({"date": d["daily"]["time"],
                          "air_tmax": d["daily"]["temperature_2m_max"]})
    return hourly[["date", "hour", "air_t"]], daily


def add_features(df, hourly, daily):
    doy = pd.to_datetime(df["date"]).dt.dayofyear
    df = df.assign(doy_sin=np.sin(2 * np.pi * doy / 365.25),
                   doy_cos=np.cos(2 * np.pi * doy / 365.25),
                   hour_int=df["hour"].round().astype(int))
    df = (df.merge(hourly.rename(columns={"hour": "hour_int"}), on=["date", "hour_int"], how="left")
            .merge(daily, on="date", how="left"))
    return df


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    out = cfg.path("reports", "tables_dir")
    df = pd.read_csv(cfg.path("data", "dataset_csv"))
    hourly, daily = air_temperature(cfg, df["date"].unique())
    df = add_features(df, hourly, daily)
    miss = df[["air_t", "air_tmax"]].isna().mean()
    log.info("air temperature joined; missing share: hourly %.3f, daily %.3f", *miss)
    df = df.dropna(subset=["air_t", "air_tmax"])

    # 1. How static are the features, and how dynamic is the label?
    rows = []
    for c in STATIC + ["hour", "air_t", "air_tmax", "doy_sin"]:
        # variance of the column within one location-block vs within one scene
        blk = (df["lon"].round(2).astype(str) + "_" + df["lat"].round(2).astype(str))
        within_site = df.groupby(blk)[c].std().mean()
        within_scene = df.groupby("granule")[c].std().mean()
        rows.append({"column": c, "sd_overall": round(df[c].std(), 3),
                     "mean_sd_within_site": round(within_site, 3),
                     "mean_sd_within_scene": round(within_scene, 3)})
    for c in ("lst_c", "dlst_c"):
        blk = (df["lon"].round(2).astype(str) + "_" + df["lat"].round(2).astype(str))
        rows.append({"column": f"{c} (label)", "sd_overall": round(df[c].std(), 3),
                     "mean_sd_within_site": round(df.groupby(blk)[c].std().mean(), 3),
                     "mean_sd_within_scene": round(df.groupby("granule")[c].std().mean(), 3)})
    stat = pd.DataFrame(rows)
    stat.to_csv(out / "static_vs_dynamic.csv", index=False)
    log.info("\n%s", stat.to_string(index=False))

    # 2. Does any time-varying feature help, on either target?
    sets = {
        "base (6)": BASE,
        "base + doy": BASE + ["doy_sin", "doy_cos"],
        "base + air_t": BASE + ["air_t"],
        "base + air_tmax": BASE + ["air_tmax"],
        "base + doy + air_t + air_tmax": BASE + ["doy_sin", "doy_cos", "air_t", "air_tmax"],
        "no hour (5 static)": STATIC,
        "static + air_t (no hour)": STATIC + ["air_t"],
    }
    res = []
    for target in ("dlst", "lst"):
        for name, feats in sets.items():
            s = cross_validate(model_factories(cfg)["RandomForest"], df, feats,
                               TARGETS[target], "spatial_temporal", cfg, 3)
            res.append({"target": target, "feature_set": name, "n_features": len(feats),
                        "r2": round(s["r2_mean"], 4), "r2_std": round(s["r2_std"], 4),
                        "rmse_c": round(s["rmse_c_mean"], 3)})
            log.info("  %-5s %-30s R2 %+.4f", target, name, s["r2_mean"])
    r = pd.DataFrame(res)
    r.to_csv(out / "dynamic_features.csv", index=False)
    log.info("\n%s", r.to_string(index=False))
    log.info("\nTables -> %s", out)


if __name__ == "__main__":
    main()
