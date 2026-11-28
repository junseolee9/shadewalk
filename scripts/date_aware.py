"""Does making the model date-aware help, and how much could it possibly help?

    python -m scripts.date_aware --stage ceiling   # free, reads existing tables
    python -m scripts.date_aware --stage model     # leave-one-date-out over the variants
    python -m scripts.date_aware --stage routes    # per-date route benchmark (offline)

The shipped model cannot vary with the date: five of its six features are properties of a
place, `hour` enters as a scalar, and the `dlst` target removes the scene level. Reviewers
called that static. This script asks two questions in order.

1. *How much is date-awareness worth at most?* The observed coolest route changes from scene
   to scene, so a date-blind model can at best always answer with each pair's modal winner.
   That share is the ceiling, and the gap between it and the current model is the only
   headroom date-awareness can claim.

2. *Can we actually move into that gap?* Four model variants are scored with
   leave-one-date-out, including a two-part pattern x amplitude model. Because every date in
   this dataset has exactly one overpass, any date-varying covariate is also a scene
   identifier, so a permutation control -- the same covariates shuffled across dates -- runs
   alongside and has to erase the gain.

Writes reports/tables/date_ceiling.csv, date_aware_model.csv and per_date_benchmark.csv.
"""
import argparse
import logging
import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from shadewalk.config import load_config
from shadewalk.model import TARGETS, model_factories

from scripts.dynamic_features import air_temperature
from scripts.robustness import subsample

log = logging.getLogger(__name__)

BASE = ["lat", "lon", "canopy_100m", "impervious_100m", "elevation_m", "hour"]
SCENE_COVARS = ["solar_elev", "solar_azim", "air_t", "air_tmax", "doy_sin", "doy_cos"]
MIN_PAIR_SCENES = 20      # dates thinner than this are reported separately, not in headlines


# ----------------------------------------------------------------- solar geometry

def solar_position(lat, lon, local_dt, tz="America/Los_Angeles"):
    """Solar elevation and azimuth in degrees (NOAA's low-precision formulae).

    Physically the variable that should matter: the same canopy shades differently when the
    sun is at 25 degrees than at 75, and unlike raw `hour` it is comparable across dates.
    """
    aware = local_dt.replace(tzinfo=ZoneInfo(tz))
    utc_offset_h = aware.utcoffset().total_seconds() / 3600
    doy = aware.timetuple().tm_yday
    hour = aware.hour + aware.minute / 60 + aware.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hour * 60 + eqtime + 4 * lon - 60 * utc_offset_h
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    cos_zen = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    cos_zen = min(1.0, max(-1.0, cos_zen))
    zen = math.acos(cos_zen)
    elev = 90 - math.degrees(zen)
    denom = math.sin(zen) * math.cos(la)
    cos_az = ((math.sin(la) * cos_zen - math.sin(decl)) / denom) if abs(denom) > 1e-9 else 0.0
    az = math.degrees(math.acos(min(1.0, max(-1.0, cos_az))))
    return elev, (360 - az if ha > 0 else az)


def scene_table(cfg, df):
    """One row per granule: its anomaly scale and every covariate that varies by date."""
    s = (df.groupby("granule")
           .agg(date=("date", "first"), hour=("hour", "first"),
                lat=("lat", "mean"), lon=("lon", "mean"),
                scene_mean_c=("scene_mean_c", "first"),
                scene_sd=("dlst_c", "std"), n=("dlst_c", "size"))
           .reset_index())
    elev, azim = [], []
    for _, r in s.iterrows():
        dt = datetime.strptime(r["date"], "%Y-%m-%d").replace(
            hour=int(r["hour"]), minute=int(round((r["hour"] % 1) * 60)) % 60)
        e, a = solar_position(r["lat"], r["lon"], dt)
        elev.append(e)
        azim.append(a)
    s["solar_elev"], s["solar_azim"] = elev, azim
    doy = pd.to_datetime(s["date"]).dt.dayofyear
    s["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    s["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    hourly, daily = air_temperature(cfg, s["date"].unique())
    s["hour_int"] = s["hour"].round().astype(int)
    s = (s.merge(hourly.rename(columns={"hour": "hour_int"}), on=["date", "hour_int"], how="left")
           .merge(daily, on="date", how="left"))
    return s.drop(columns=["hour_int"])


def add_covariates(df, scenes):
    """Join the scene covariates onto the pixel table and form the interaction terms."""
    cols = ["granule", "scene_sd"] + SCENE_COVARS
    out = df.merge(scenes[cols], on="granule", how="left")
    z = (out["air_tmax"] - out["air_tmax"].mean()) / out["air_tmax"].std()
    out["air_tmax_z"] = z
    e = out["solar_elev"] / 90.0
    out["canopy_x_solar"] = out["canopy_100m"] * e
    out["canopy_x_airt"] = out["canopy_100m"] * z
    out["imperv_x_solar"] = out["impervious_100m"] * e
    out["imperv_x_airt"] = out["impervious_100m"] * z
    out["elev_x_airt"] = out["elevation_m"] * z
    out["dlst_z"] = out["dlst_c"] / out["scene_sd"]
    return out


INTERACTIONS = ["canopy_x_solar", "canopy_x_airt", "imperv_x_solar", "imperv_x_airt",
                "elev_x_airt"]


# ----------------------------------------------------------------- 1. the ceiling

def ceiling(cfg, out):
    """How often could a single date-blind answer per pair be right at all?"""
    ev = pd.read_csv(out / "observed_vs_predicted.csv")
    ev["date"] = pd.to_datetime(ev["date"].astype(str), format="%Y%m%d")
    # the date in that table comes from the granule key and is UTC; the training table is
    # local, and an evening overpass lands a day later in UTC
    hours = ev.groupby("date")["hour"].first()
    shift = hours >= 17
    ev["local_date"] = ev["date"] - pd.to_timedelta(ev["date"].map(shift).astype(int), unit="D")
    per_date = ev.groupby("local_date").size()
    thin = per_date[per_date < MIN_PAIR_SCENES]
    log.info("%d dates, %d below %d pair-scenes (%s)", len(per_date), len(thin),
             MIN_PAIR_SCENES, ", ".join(d.strftime("%m-%d") for d in thin.index))

    rows = []
    for (mode, pair), g in ev.groupby(["mode", "pair"]):
        if len(g) < 5:
            continue
        vc = g["len_obs_m"].value_counts()          # route length identifies the candidate
        rows.append({"mode": mode, "pair": pair, "scenes": len(g),
                     "distinct_winners": len(vc), "modal_share": vc.iloc[0] / len(g),
                     "obs_spread_mean": g["obs_spread_c"].mean(),
                     "obs_spread_sd": g["obs_spread_c"].std()})
    c = pd.DataFrame(rows)
    summary = pd.DataFrame([{
        "pairs": len(c),
        "mean_distinct_winners": round(c["distinct_winners"].mean(), 3),
        "pairs_with_stable_winner_pct": round(100 * (c["distinct_winners"] == 1).mean(), 1),
        "ceiling_top1_pct": round(100 * c["modal_share"].mean(), 1),
        "current_top1_pct": round(100 * ev["top1_agree"].mean(), 1),
        "headroom_pts": round(100 * (c["modal_share"].mean() - ev["top1_agree"].mean()), 1),
        "obs_spread_mean_c": round(c["obs_spread_mean"].mean(), 3),
        "obs_spread_between_date_sd_c": round(c["obs_spread_sd"].mean(), 3),
    }])
    keep = ev[ev["local_date"].map(per_date) >= MIN_PAIR_SCENES]
    by_date = (keep.groupby("local_date")
                   .agg(pair_scenes=("pair", "size"), pairwise_acc=("pairwise_acc", "mean"),
                        top1=("top1_agree", "mean"), corr=("corr_pearson", "median"),
                        obs_spread_c=("obs_spread_c", "mean"))
                   .reset_index())
    by_date[["pairwise_acc", "top1"]] *= 100
    # the overpass hour is what separates a good day from a bad one; carry it so the
    # figure can show it without re-deriving the scene table
    hours = keep.groupby("local_date")["hour"].first()
    by_date["overpass_hour"] = by_date["local_date"].map(hours).round(2)
    by_date = by_date.round(2)
    by_date.to_csv(out / "date_ceiling.csv", index=False)
    summary.to_csv(out / "date_ceiling_summary.csv", index=False)
    log.info("\n%s\n\n%s", summary.to_string(index=False), by_date.to_string(index=False))
    return summary


# ----------------------------------------------------------------- 2. the variants

def lodo(df, features, cfg, target="dlst_c", two_part=False, scenes=None):
    """Leave-one-date-out, one row per held-out date. Mirrors scripts.robustness."""
    make = model_factories(cfg)["RandomForest"]
    rows = []
    for d in sorted(df["date"].unique()):
        te = df["date"].to_numpy() == d
        if te.sum() < 200 or (~te).sum() < 1000:
            continue
        tr, tev = df[~te], df[te]
        if two_part:
            # pattern on the standardised anomaly, amplitude from the scene covariates only
            m = make().fit(tr[features], tr["dlst_z"])
            sc_tr = scenes[scenes["date"] != d]
            sc_te = scenes[scenes["date"] == d]
            amp = make().fit(sc_tr[SCENE_COVARS], sc_tr["scene_sd"])
            sd_hat = dict(zip(sc_te["granule"], amp.predict(sc_te[SCENE_COVARS])))
            pred = m.predict(tev[features]) * tev["granule"].map(sd_hat).to_numpy()
        else:
            m = make().fit(tr[features], tr[target])
            pred = m.predict(tev[features])
        y = tev["dlst_c"].to_numpy()
        ss = ((y - y.mean()) ** 2).sum()
        rows.append({"date": d, "n_test": int(te.sum()),
                     "rmse_c": float(np.sqrt(((y - pred) ** 2).mean())),
                     "r2": float(1 - ((y - pred) ** 2).sum() / ss)})
    return pd.DataFrame(rows)


def run_models(cfg, out):
    df = pd.read_csv(cfg.path("data", "dataset_csv"))
    scenes = scene_table(cfg, df)
    log.info("solar elevation across scenes: %.1f to %.1f deg",
             scenes["solar_elev"].min(), scenes["solar_elev"].max())
    df = add_covariates(df, scenes)
    df = subsample(df, cfg["model"].get("grid_rows", 60000), cfg["preprocess"]["random_seed"])
    log.info("%d rows after granule-stratified subsample", len(df))

    rng = np.random.default_rng(cfg["preprocess"]["random_seed"])
    # control: give each scene another scene's covariates, keeping the marginal distribution
    shuffled = scenes.copy()
    order = rng.permutation(len(shuffled))
    for c in SCENE_COVARS:
        shuffled[c] = shuffled[c].to_numpy()[order]
    df_ctrl = add_covariates(df.drop(columns=SCENE_COVARS + ["scene_sd", "air_tmax_z",
                                                             "dlst_z"] + INTERACTIONS),
                             shuffled)

    variants = {
        "1 static baseline": (df, BASE, False),
        "2 + scene covariates": (df, BASE + SCENE_COVARS, False),
        "3 + interactions": (df, BASE + SCENE_COVARS + INTERACTIONS, False),
        "4 pattern x amplitude": (df, BASE, True),
        "5 control: shuffled covariates": (df_ctrl, BASE + SCENE_COVARS + INTERACTIONS, False),
    }
    per_date, summary = [], []
    for name, (data, feats, two_part) in variants.items():
        sc = shuffled if name.startswith("5") else scenes
        r = lodo(data, feats, cfg, two_part=two_part, scenes=sc)
        r["variant"] = name
        per_date.append(r)
        summary.append({"variant": name, "n_features": len(feats), "dates": len(r),
                        "r2_mean": round(r["r2"].mean(), 4), "r2_median": round(r["r2"].median(), 4),
                        "r2_sd": round(r["r2"].std(), 4), "r2_min": round(r["r2"].min(), 4),
                        "r2_max": round(r["r2"].max(), 4),
                        "rmse_c": round(r["rmse_c"].mean(), 3)})
        log.info("  %-32s LODO R2 %+.4f +/- %.4f", name, r["r2"].mean(), r["r2"].std())
    pd.concat(per_date, ignore_index=True).to_csv(out / "date_aware_lodo.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / "date_aware_model.csv", index=False)
    log.info("\n%s", s.to_string(index=False))
    return s


# ----------------------------------------------------------------- 3. route benchmark

def route_features(lc, routes, spacing):
    """Land-cover columns per candidate route, sampled once and reused for every scene."""
    from shadewalk.routing import densify
    out = []
    for r in routes:
        pts = densify(r.coords, spacing)
        f = lc.features(pts[:, 0], pts[:, 1])
        cols = {"lat": pts[:, 1], "lon": pts[:, 0]}
        for name, vals in f.items():
            fill = float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
            cols[name] = np.nan_to_num(vals, nan=fill)
        out.append((r, pts, pd.DataFrame(cols)))
    return out


def predict_route(frame, feats, model, scene_row, two_part=False, sd_hat=None):
    """Mean predicted anomaly of one route under one scene's covariates."""
    X = frame.copy()
    X["hour"] = scene_row["hour"]
    for c in SCENE_COVARS:
        X[c] = scene_row[c]
    X["air_tmax_z"] = scene_row["air_tmax_z"]
    e = scene_row["solar_elev"] / 90.0
    X["canopy_x_solar"] = X["canopy_100m"] * e
    X["canopy_x_airt"] = X["canopy_100m"] * scene_row["air_tmax_z"]
    X["imperv_x_solar"] = X["impervious_100m"] * e
    X["imperv_x_airt"] = X["impervious_100m"] * scene_row["air_tmax_z"]
    X["elev_x_airt"] = X["elevation_m"] * scene_row["air_tmax_z"]
    p = model.predict(X[feats])
    return float(p.mean()) * (sd_hat if two_part else 1.0)


def run_routes(cfg, out):
    """Score each variant against the observed scene of the day, reported per date."""
    from shadewalk.ecostress import find_granules
    from shadewalk.landcover import LandCover
    from scripts.observed_vs_predicted import (MIN_VALID_SHARE, SceneLST, cached_pairs,
                                               load_candidates)

    pre, rt = cfg["preprocess"], cfg["routing"]
    spacing, cap = rt["sample_spacing_m"], rt.get("max_candidates")
    df = pd.read_csv(cfg.path("data", "dataset_csv"))
    scenes = scene_table(cfg, df)
    full = add_covariates(df, scenes)
    train = subsample(full, cfg["model"].get("grid_rows", 60000),
                      cfg["preprocess"]["random_seed"])
    air_z_mean, air_z_sd = full["air_tmax"].mean(), full["air_tmax"].std()
    scenes["air_tmax_z"] = (scenes["air_tmax"] - air_z_mean) / air_z_sd

    variants = {
        "static baseline": (BASE, False),
        "+ interactions": (BASE + SCENE_COVARS + INTERACTIONS, False),
        "pattern x amplitude": (BASE, True),
    }
    make = model_factories(cfg)["RandomForest"]

    lc = LandCover.from_config(cfg)
    pairs = [(mode, p, c) for mode, pp, c in cached_pairs(cfg) for _, p in pp.iterrows()]
    cachedf = {}
    for mode, p, cdir in pairs:
        routes = load_candidates(cdir, int(p["pair"]), cap)
        if len(routes) >= 2:
            cachedf[(mode, int(p["pair"]))] = route_features(lc, routes, spacing)
    log.info("%d pairs with cached candidates, land cover sampled once each", len(cachedf))

    granules = {g.key: g for g in find_granules(cfg.path("data", "ecostress_dir"))}
    rows, fitted = [], {}
    for _, sc_row in scenes.iterrows():
        g = granules.get(sc_row["granule"])
        if g is None:
            continue
        date = sc_row["date"]
        if date not in fitted:                      # leave-this-date-out, once per date
            tr = train[train["date"] != date]
            sc_tr = scenes[scenes["date"] != date]
            amp = make().fit(sc_tr[SCENE_COVARS], sc_tr["scene_sd"])
            fitted[date] = {
                name: (feats, two_part,
                       make().fit(tr[feats], tr["dlst_z" if two_part else "dlst_c"]),
                       amp if two_part else None)
                for name, (feats, two_part) in variants.items()}
            log.info("  fitted %d variants holding out %s", len(variants), date)
        try:
            scene = SceneLST(g, pre["keep_qc_values"], tuple(pre["lst_valid_range_c"]),
                             pre["max_lst_err_k"])
        except Exception:
            continue
        smean = float(sc_row["scene_mean_c"])
        sd_hat = float(fitted[date]["pattern x amplitude"][3]
                       .predict(pd.DataFrame([sc_row])[SCENE_COVARS])[0])
        for key, prepped in cachedf.items():
            obs, dist, preds = [], [], {k: [] for k in variants}
            for r, pts, frame in prepped:
                v = scene.sample(pts[:, 0], pts[:, 1])
                if np.isfinite(v).mean() < MIN_VALID_SHARE:
                    continue
                obs.append(float(np.nanmean(v)) - smean)
                dist.append(r.distance_m)
                for name, (feats, two_part, mdl, _) in fitted[date].items():
                    preds[name].append(predict_route(frame, feats, mdl, sc_row,
                                                     two_part, sd_hat))
            if len(obs) < 2:
                continue
            o, d = np.array(obs), np.array(dist)
            i, j = np.triu_indices(len(o), k=1)
            for name, q in preds.items():
                q = np.array(q)
                rows.append({
                    "variant": name, "granule": sc_row["granule"], "date": date,
                    "mode": key[0], "pair": key[1], "n_candidates": len(o),
                    "pairwise_acc": float((np.sign(q[i] - q[j]) == np.sign(o[i] - o[j])).mean()),
                    "top1_agree": bool(int(np.argmin(q)) == int(np.argmin(o))),
                    "len_diff_pct": float(100 * (d[int(np.argmin(q))] / d[int(np.argmin(o))] - 1)),
                    "obs_drop_of_pick_c": float(o[0] - o[int(np.argmin(q))]),
                    "obs_drop_available_c": float(o[0] - o.min()),
                    "pred_spread_c": float(q.max() - q.min()),
                })
    lc.close()

    ev = pd.DataFrame(rows)
    ev.to_csv(out / "per_date_benchmark_rows.csv", index=False)
    per_date = ev.groupby(["variant", "date"]).size().rename("n").reset_index()
    thick = per_date[per_date["n"] >= MIN_PAIR_SCENES][["variant", "date"]]
    keep = ev.merge(thick, on=["variant", "date"])
    log.info("%d rows, %d kept after dropping dates below %d pair-scenes",
             len(ev), len(keep), MIN_PAIR_SCENES)

    def agg(g):
        # `date` is a grouping column in the per-date call, so it is not visible here
        return pd.Series({
            "pair_scenes": len(g),
            "pairwise_acc_pct": round(100 * g["pairwise_acc"].mean(), 2),
            "top1_pct": round(100 * g["top1_agree"].mean(), 2),
            "len_diff_pct": round(g["len_diff_pct"].mean(), 2),
            "captured_pct": round(100 * g["obs_drop_of_pick_c"].sum()
                                  / g["obs_drop_available_c"].sum(), 2),
            "pred_spread_c": round(g["pred_spread_c"].mean(), 3)})

    summary = keep.groupby("variant").apply(agg, include_groups=False).reset_index()
    summary.to_csv(out / "per_date_benchmark.csv", index=False)
    bydate = keep.groupby(["variant", "date"]).apply(agg, include_groups=False).reset_index()
    bydate.to_csv(out / "per_date_benchmark_by_date.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))
    log.info("\n%s", bydate.pivot(index="date", columns="variant",
                                  values="top1_pct").round(1).to_string())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["ceiling", "model", "routes", "all"], default="all")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    out = cfg.path("reports", "tables_dir")
    if args.stage in ("ceiling", "all"):
        ceiling(cfg, out)
    if args.stage in ("model", "all"):
        run_models(cfg, out)
    if args.stage in ("routes", "all"):
        run_routes(cfg, out)
    log.info("\nTables -> %s", out)


if __name__ == "__main__":
    main()
