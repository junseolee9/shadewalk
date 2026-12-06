"""Does the model rank routes the way the satellite does? (reviewer question)

    python -m scripts.observed_vs_predicted                                # June-July, all three designs
    python -m scripts.observed_vs_predicted --months 6 7 8 --modes stratified cross   # the earlier run

The route evaluation so far compares *predicted* temperatures. This script replaces the
model with the thing it was trained on --- the observed ECOSTRESS scene --- and asks whether
the two agree about which candidate route is cooler.

For every cached origin--destination pair and every granule whose tile actually covers that
pair, we sample observed LST along each candidate at the configured spacing, apply the same
cloud/water/QC/error masks used to build the training table, and subtract the scene mean so
observed and predicted are both *within-scene anomalies*. The model is evaluated at the
scene's own overpass hour. We then report, per scene:

  corr_pearson / corr_spearman  across candidates, predicted vs observed route anomaly
  top1_agree                    do both pick the same coolest candidate?
  near_agree                    is the model's pick within --tol degC (observed) of the
                                satellite's coolest? ("a similarly cool route")
  pick_overlap                  share of the model's pick that runs along the satellite's
                                pick (1 = the same streets)
  pick_obs_rank                 where the model's pick ranks on the observed surface (1 = best)
  pairwise_acc                  over all candidate pairs, same ordering?
  len_diff_pct                  how much longer is the model's pick than the satellite's?

and, pooled over every scored candidate route, the correlation between predicted and
observed route temperature (raw, and after removing each pair-scene's mean, which isolates
the within-trip ordering the router actually uses).

Three sampling designs are read from the on-disk route cache: the canopy-stratified and
cross-stratum pairs of scripts.evaluate_routes, and the Olympic-venue trips of
scripts.venues (up to --venue-candidates routes each). No API calls are made.

Writes, under reports/tables:
  observed_vs_predicted.csv            one row per pair x scene
  observed_vs_predicted_routes.csv     one row per pair x scene x candidate
  observed_vs_predicted_summary.csv    per design and overall
  observed_vs_predicted_by_month.csv   the same, split by month
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor

from shadewalk import model as M
from shadewalk.config import load_config
from shadewalk.dataset import load_table
from shadewalk.ecostress import find_granules, to_celsius
from shadewalk.landcover import LandCover
from shadewalk.recommend import Recommender
from shadewalk.routing import Route, _overlap, densify

log = logging.getLogger(__name__)
MIN_VALID_SHARE = 0.6   # a candidate needs this share of its samples inside valid pixels
MODES = ("stratified", "cross", "venues")


def fit_without_date(tab, features, target_col, date, cfg):
    """The shipped forest's settings, refit on every training row except one date's."""
    m = cfg["model"]
    tr = tab[tab["date"] != date]
    return RandomForestRegressor(
        n_estimators=m["n_estimators"], min_samples_leaf=m["min_samples_leaf"],
        max_depth=m.get("max_depth"), max_features=m["max_features"], n_jobs=-1,
        random_state=cfg["preprocess"]["random_seed"]).fit(tr[features], tr[target_col])


class SceneLST:
    """Masked observed LST of one granule, sampleable at lon/lat."""

    def __init__(self, g, keep_qc, valid_range_c, max_err_k):
        with rasterio.open(g.layers["LST"]) as src:
            self.lst = to_celsius(src.read(1), src)
            self.transform, self.crs = src.transform, src.crs
        valid = (np.isfinite(self.lst) & (self.lst >= valid_range_c[0])
                 & (self.lst <= valid_range_c[1]))
        for layer, test in (("cloud", lambda a: a == 0), ("water", lambda a: a == 0),
                            ("QC", lambda a: np.isin(a.astype("uint16") & 0b11, keep_qc)),
                            ("LST_err", lambda a: np.isfinite(a) & (a <= max_err_k))):
            p = g.layers.get(layer)
            if p is None:
                continue
            with rasterio.open(p) as src:
                a = src.read(1).astype("float64")
            with np.errstate(invalid="ignore"):
                valid &= test(a)
        self.lst = np.where(valid, self.lst, np.nan)
        self.to_crs = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)

    def sample(self, lon, lat):
        xs, ys = self.to_crs.transform(np.asarray(lon), np.asarray(lat))
        rows, cols = rasterio.transform.rowcol(self.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)
        out = np.full(rows.shape, np.nan)
        ok = ((rows >= 0) & (rows < self.lst.shape[0])
              & (cols >= 0) & (cols < self.lst.shape[1]))
        out[ok] = self.lst[rows[ok], cols[ok]]
        return out


def pair_list_path(cfg, provider, mode) -> Path:
    base = cfg.path("data", "dataset_csv").parent
    return base / (f"venue_pairs_{provider}.csv" if mode == "venues"
                   else f"route_pairs_{provider}_{mode}.csv")


def cached_pairs(cfg, provider="freeroute", modes=MODES):
    """Every pair list with a route cache on disk, as (mode, pairs DataFrame, cache dir)."""
    cache_root = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes" / provider
    for mode in modes:
        p, c = pair_list_path(cfg, provider, mode), cache_root / mode
        if p.exists() and c.is_dir():
            yield mode, pd.read_csv(p), c
        else:
            log.warning("  %s: no pair list (%s) or cache (%s), skipped", mode, p.name, c)


def load_candidates(cache_dir: Path, pair: int, cap):
    f = cache_dir / f"pair_{pair:04d}.json"
    if not f.exists():
        return []
    d = json.loads(f.read_text())
    if d.get("error"):
        return []
    rs = d["routes"][:cap] if cap else d["routes"]
    return [Route(r["name"], [tuple(c) for c in r["coords"]], r["distance_m"], r["source"])
            for r in rs]


def compare(obs, pred, dist, routes=None, tol_c=0.25):
    """Agreement between observed and predicted route anomalies for one pair in one scene.

    obs, pred, dist: one value per candidate. `routes` (same order) enables the overlap
    measure. Index 0 must be the first cached route, as in the earlier tables.
    """
    o, q, d = np.asarray(obs, float), np.asarray(pred, float), np.asarray(dist, float)
    i, j = np.triu_indices(len(o), k=1)
    agree = np.sign(q[i] - q[j]) == np.sign(o[i] - o[j])
    mi, oi = int(np.argmin(q)), int(np.argmin(o))
    short = int(np.argmin(d))
    rank = int((o < o[mi]).sum()) + 1                  # 1 = the observed coolest
    overlap = 1.0 if mi == oi else (
        _overlap(routes[mi], routes[oi]) if routes is not None else np.nan)
    return {
        "n_candidates": len(o),
        "obs_spread_c": round(float(o.max() - o.min()), 3),
        "pred_spread_c": round(float(q.max() - q.min()), 3),
        "corr_pearson": round(float(pearsonr(q, o)[0]), 4) if len(o) > 2 and np.ptp(q) > 0 and np.ptp(o) > 0 else np.nan,
        "corr_spearman": round(float(spearmanr(q, o)[0]), 4) if len(o) > 2 and np.ptp(q) > 0 and np.ptp(o) > 0 else np.nan,
        "top1_agree": bool(mi == oi),
        "near_agree": bool(o[mi] - o[oi] <= tol_c),
        "pick_obs_rank": rank,
        "pick_overlap": round(float(overlap), 3),
        "chance_top1": round(1.0 / len(o), 4),
        "pairwise_acc": round(float(agree.mean()), 4),
        "len_model_m": round(float(d[mi])),
        "len_obs_m": round(float(d[oi])),
        "len_diff_pct": round(100 * (d[mi] / d[oi] - 1), 2),
        # cooling relative to the first cached route (kept for the earlier tables) ...
        "obs_drop_of_model_pick_c": round(float(o[0] - o[mi]), 3),
        "obs_drop_available_c": round(float(o[0] - o.min()), 3),
        # ... and relative to the shortest candidate, which is what a walker would take
        "obs_gain_vs_shortest_model_c": round(float(o[short] - o[mi]), 3),
        "obs_gain_vs_shortest_best_c": round(float(o[short] - o[oi]), 3),
    }


def pooled(routes_df):
    """Correlation over every scored candidate: raw, and within pair-scene (demeaned)."""
    r = routes_df.dropna(subset=["obs_dlst_c", "pred_dlst_c"])
    if len(r) < 3:
        return {}
    key = ["granule", "mode", "pair"]
    od = r["obs_dlst_c"] - r.groupby(key)["obs_dlst_c"].transform("mean")
    pdm = r["pred_dlst_c"] - r.groupby(key)["pred_dlst_c"].transform("mean")
    return {"pooled_routes": len(r),
            "pooled_pearson": round(float(pearsonr(r["pred_dlst_c"], r["obs_dlst_c"])[0]), 3),
            "pooled_spearman": round(float(spearmanr(r["pred_dlst_c"], r["obs_dlst_c"])[0]), 3),
            "within_trip_pearson": round(float(pearsonr(pdm, od)[0]), 3),
            "mean_abs_error_c": round(float((r["pred_dlst_c"] - r["obs_dlst_c"]).abs().mean()), 3)}


def summarise(ev, routes_df):
    def block(g, rt):
        s = {
            "pair_scenes": len(g),
            "pairs": g[["mode", "pair"]].drop_duplicates().shape[0],
            "scenes": g["granule"].nunique(),
            "mean_candidates": round(g["n_candidates"].mean(), 2),
            "median_corr_pearson": round(g["corr_pearson"].median(), 3),
            "median_corr_spearman": round(g["corr_spearman"].median(), 3),
            "top1_agreement_pct": round(100 * g["top1_agree"].mean(), 1),
            "chance_top1_pct": round(100 * g["chance_top1"].mean(), 1),
            "near_agreement_pct": round(100 * g["near_agree"].mean(), 1),
            "mean_pick_obs_rank": round(g["pick_obs_rank"].mean(), 2),
            "mean_pick_overlap": round(g["pick_overlap"].mean(), 3),
            "pairwise_acc_pct": round(100 * g["pairwise_acc"].mean(), 1),
            "mean_len_diff_pct": round(g["len_diff_pct"].mean(), 2),
            "median_len_diff_pct": round(g["len_diff_pct"].median(), 2),
            "obs_cooling_captured_c": round(g["obs_drop_of_model_pick_c"].mean(), 3),
            "obs_cooling_available_c": round(g["obs_drop_available_c"].mean(), 3),
            "obs_gain_vs_shortest_model_c": round(g["obs_gain_vs_shortest_model_c"].mean(), 3),
            "obs_gain_vs_shortest_best_c": round(g["obs_gain_vs_shortest_best_c"].mean(), 3),
        }
        s.update(pooled(rt))
        return pd.Series(s)

    rows = {m: block(g, routes_df[routes_df["mode"] == m]) for m, g in ev.groupby("mode")}
    rows["all"] = block(ev, routes_df)
    by_month = pd.DataFrame({
        f"{mode}_{month:02d}": block(g, routes_df[(routes_df["mode"] == mode)
                                                  & (routes_df["month"] == month)])
        for (mode, month), g in ev.groupby(["mode", "month"])}).T
    return pd.DataFrame(rows).T, by_month


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--provider", choices=["ors", "freeroute"], default="freeroute")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--months", type=int, nargs="+", default=[6, 7],
                    help="scene months to evaluate (review: June-July). 6 7 8 = the earlier run")
    ap.add_argument("--tol", type=float, default=0.25,
                    help="degC: the model's pick counts as 'similarly cool' within this of the best")
    ap.add_argument("--venue-candidates", type=int, default=8,
                    help="candidate cap for venue trips (scripts.venues --candidates)")
    ap.add_argument("--model", choices=["base", "v2"], default="base",
                    help="v2 = the 20-feature model; each scene is predicted with its own date's "
                         "weather and sun. Tables get a _v2 suffix")
    ap.add_argument("--holdout-date", action="store_true",
                    help="refit the model without each scene's date before scoring that scene "
                         "(out-of-sample in time). Tables get a _heldout suffix")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    out = cfg.path("reports", "tables_dir")
    sfx = ("_v2" if args.model == "v2" else "") + ("_heldout" if args.holdout_date else "")
    if args.model == "v2":
        cfg["model"]["path"] = cfg["model"]["v2_path"]
        groups = json.loads(cfg.path("model", "metrics_path").with_name("metrics_v2.json")
                            .read_text())["groups"]
        cfg["features"]["groups"] = groups
    pre, rt = cfg["preprocess"], cfg["routing"]
    spacing = rt["sample_spacing_m"]
    caps = {"stratified": rt.get("max_candidates"), "cross": rt.get("max_candidates"),
            "venues": args.venue_candidates}

    # scene means come from the training table, so observed anomalies are defined exactly
    # as the model's target is
    df = pd.read_csv(cfg.path("data", "dataset_csv"),
                     usecols=["granule", "scene_mean_c", "hour", "date"])
    scene = df.groupby("granule")[["scene_mean_c", "hour", "date"]].first()
    scene["month"] = pd.to_datetime(scene["date"]).dt.month
    scene = scene[scene["month"].isin(args.months)]
    granules = [g for g in find_granules(cfg.path("data", "ecostress_dir")) if g.key in scene.index]
    log.info("%d granules in months %s with a scene mean in the training table",
             len(granules), args.months)

    lc = LandCover.from_config(cfg)
    # the router is never called: candidates come from the cache
    shipped, features, target = M.load(cfg)
    rec = Recommender(cfg, (shipped, features, target), None, lc)
    tab = None
    if args.holdout_date:
        tab = load_table(cfg)
        tab["date"] = tab["date"].astype(str)
        log.info("held-out dates: refitting on %d rows minus each scene's date", len(tab))
    work = []
    for mode, pairs, c in cached_pairs(cfg, args.provider, args.modes):
        for _, p in pairs.iterrows():
            routes = load_candidates(c, int(p["pair"]), caps[mode])
            if len(routes) >= 2:
                pts = [densify(r.coords, spacing) for r in routes]
                work.append((mode, p, routes, pts))
    log.info("%d cached pairs with >= 2 candidates (%s)", len(work),
             pd.Series([w[0] for w in work]).value_counts().to_dict())

    # predictions depend on the hour (and, for v2, the date), so cache them per scene time;
    # the cache is cleared whenever the model is refit
    pred_cache = {}

    def predict(mode, pair, k, route, hour, day):
        key = (mode, pair, k, hour, day)
        if key not in pred_cache:
            dates = [pd.Timestamp(day).date()] if args.model == "v2" else None
            pred_cache[key] = rec._stats(route, hour, use_model=True, dates=dates).mean_lst_c
        return pred_cache[key]

    granules = sorted(granules, key=lambda g: str(scene.loc[g.key, "date"]))
    fitted_for = None
    rows, route_rows = [], []
    for gi, g in enumerate(granules, 1):
        day = str(scene.loc[g.key, "date"])
        if args.holdout_date and day != fitted_for:
            log.info("  refitting without %s", day)
            rec = Recommender(cfg, (fit_without_date(tab, features, M.TARGETS[target], day, cfg),
                                    features, target), None, lc)
            pred_cache.clear()
            fitted_for = day
        try:
            sc = SceneLST(g, pre["keep_qc_values"], tuple(pre["lst_valid_range_c"]),
                          pre["max_lst_err_k"])
        except Exception as e:                      # a corrupt or partial download
            log.warning("  %s unreadable: %s", g.key, e)
            continue
        hour = float(scene.loc[g.key, "hour"])
        smean = float(scene.loc[g.key, "scene_mean_c"])
        month = int(scene.loc[g.key, "month"])
        date = g.key.split("_")[-3][:8]
        for mode, p, routes, pts in work:
            pair = int(p["pair"])
            keep, obs, pred, dist = [], [], [], []
            for k, (r, xy) in enumerate(zip(routes, pts)):
                v = sc.sample(xy[:, 0], xy[:, 1])
                if np.isfinite(v).mean() < MIN_VALID_SHARE:
                    continue
                keep.append(r)
                obs.append(float(np.nanmean(v)) - smean)
                pred.append(predict(mode, pair, k, r, hour, day))
                dist.append(r.distance_m)
            if len(obs) < 2:
                continue
            ctx = {"granule": g.key, "date": date, "month": month, "hour": round(hour, 2),
                   "mode": mode, "pair": pair,
                   "stratum": p.get("stratum", p.get("kind", "all")),
                   "venue": p.get("venue", "")}
            rows.append({**ctx, **compare(obs, pred, dist, keep, args.tol)})
            for r, o_, q_ in zip(keep, obs, pred):
                route_rows.append({**ctx, "route": r.name, "distance_m": round(r.distance_m),
                                   "obs_dlst_c": round(o_, 3), "pred_dlst_c": round(q_, 3)})
        if gi % 10 == 0:
            log.info("  %d/%d granules, %d pair-scenes so far", gi, len(granules), len(rows))
    lc.close()

    ev, routes_df = pd.DataFrame(rows), pd.DataFrame(route_rows)
    ev.to_csv(out / f"observed_vs_predicted{sfx}.csv", index=False)
    routes_df.to_csv(out / f"observed_vs_predicted_routes{sfx}.csv", index=False)
    if ev.empty:
        log.warning("no overlapping pair/scene combinations found")
        return
    summary, by_month = summarise(ev, routes_df)
    summary.to_csv(out / f"observed_vs_predicted_summary{sfx}.csv")
    by_month.to_csv(out / f"observed_vs_predicted_by_month{sfx}.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        log.info("\n%s", summary.T.to_string())
    log.info("\nTables -> %s", out)


if __name__ == "__main__":
    main()
