"""Does the model rank routes the way the satellite does? (reviewer question)

    python -m scripts.observed_vs_predicted

The route evaluation so far compares *predicted* temperatures. This script replaces the
model with the thing it was trained on --- the observed ECOSTRESS scene --- and asks whether
the two agree about which candidate route is cooler.

For every cached origin--destination pair and every granule whose tile actually covers that
pair, we sample observed LST along each candidate at the configured spacing, apply the same
cloud/water/QC/error masks used to build the training table, and subtract the scene mean so
observed and predicted are both *within-scene anomalies*. We then report, per scene:

  corr_pearson / corr_spearman  across candidates, predicted vs observed route anomaly
  top1_agree                    do both pick the same coolest candidate?
  pairwise_acc                  over all candidate pairs, same ordering?
  len_diff_pct                  how much longer is the model's pick than the satellite's?

No API calls: routes come from the on-disk cache and LST from the local GeoTIFFs.

Writes reports/tables/observed_vs_predicted.csv (one row per pair x scene) and
reports/tables/observed_vs_predicted_summary.csv.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.stats import pearsonr, spearmanr

from shadewalk import model as M
from shadewalk.config import load_config
from shadewalk.ecostress import find_granules, to_celsius
from shadewalk.landcover import LandCover
from shadewalk.recommend import Recommender
from shadewalk.routing import FreeRouteClient, Route, densify

log = logging.getLogger(__name__)
MIN_VALID_SHARE = 0.6   # a candidate needs this share of its samples inside valid pixels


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


def cached_pairs(cfg, provider="freeroute"):
    """Every pair list with a route cache on disk, as (mode, pairs DataFrame, cache dir)."""
    base = cfg.path("data", "dataset_csv").parent
    cache_root = base.parent / "cache" / "routes" / provider
    for mode in ("stratified", "cross"):
        p, c = base / f"route_pairs_{provider}_{mode}.csv", cache_root / mode
        if p.exists() and c.is_dir():
            yield mode, pd.read_csv(p), c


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


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    out = cfg.path("reports", "tables_dir")
    pre, rt = cfg["preprocess"], cfg["routing"]
    spacing, cap = rt["sample_spacing_m"], rt.get("max_candidates")

    # scene means come from the training table, so observed anomalies are defined exactly
    # as the model's target is
    df = pd.read_csv(cfg.path("data", "dataset_csv"), usecols=["granule", "scene_mean_c", "hour"])
    scene = df.groupby("granule")[["scene_mean_c", "hour"]].first()
    granules = [g for g in find_granules(cfg.path("data", "ecostress_dir")) if g.key in scene.index]
    log.info("%d granules with a scene mean in the training table", len(granules))

    lc = LandCover.from_config(cfg)
    rec = Recommender(cfg, M.load(cfg), FreeRouteClient(cfg), lc)
    work = [(mode, p, c) for mode, pairs, c in cached_pairs(cfg)
            for _, p in pairs.iterrows()]
    log.info("%d cached pairs", len(work))

    rows = []
    for gi, g in enumerate(granules, 1):
        try:
            sc = SceneLST(g, pre["keep_qc_values"], tuple(pre["lst_valid_range_c"]),
                          pre["max_lst_err_k"])
        except Exception as e:                      # a corrupt or partial download
            log.warning("  %s unreadable: %s", g.key, e)
            continue
        hour = float(scene.loc[g.key, "hour"])
        smean = float(scene.loc[g.key, "scene_mean_c"])
        for mode, p, cache_dir in work:
            routes = load_candidates(cache_dir, int(p["pair"]), cap)
            if len(routes) < 2:
                continue
            obs, pred, dist = [], [], []
            for r in routes:
                pts = densify(r.coords, spacing)
                v = sc.sample(pts[:, 0], pts[:, 1])
                if np.isfinite(v).mean() < MIN_VALID_SHARE:
                    continue
                obs.append(float(np.nanmean(v)) - smean)
                pred.append(rec._stats(r, hour, use_model=True).mean_lst_c)
                dist.append(r.distance_m)
            if len(obs) < 2:
                continue
            o, q, d = np.array(obs), np.array(pred), np.array(dist)
            # pairwise ordering agreement over all candidate pairs in this scene
            i, j = np.triu_indices(len(o), k=1)
            agree = (np.sign(q[i] - q[j]) == np.sign(o[i] - o[j]))
            rows.append({
                "granule": g.key, "date": g.key.split("_")[-3][:8], "hour": round(hour, 2),
                "mode": mode, "pair": int(p["pair"]), "stratum": p.get("stratum", "all"),
                "n_candidates": len(o),
                "obs_spread_c": round(float(o.max() - o.min()), 3),
                "pred_spread_c": round(float(q.max() - q.min()), 3),
                "corr_pearson": round(float(pearsonr(q, o)[0]), 4) if len(o) > 2 else np.nan,
                "corr_spearman": round(float(spearmanr(q, o)[0]), 4) if len(o) > 2 else np.nan,
                "top1_agree": bool(int(np.argmin(q)) == int(np.argmin(o))),
                "pairwise_acc": round(float(agree.mean()), 4),
                "len_model_m": round(float(d[int(np.argmin(q))])),
                "len_obs_m": round(float(d[int(np.argmin(o))])),
                "len_diff_pct": round(100 * (d[int(np.argmin(q))] / d[int(np.argmin(o))] - 1), 2),
                "obs_drop_of_model_pick_c": round(float(o[0] - o[int(np.argmin(q))]), 3),
                "obs_drop_available_c": round(float(o[0] - o.min()), 3),
            })
        if gi % 10 == 0:
            log.info("  %d/%d granules, %d pair-scenes so far", gi, len(granules), len(rows))
    lc.close()

    ev = pd.DataFrame(rows)
    ev.to_csv(out / "observed_vs_predicted.csv", index=False)
    if ev.empty:
        log.warning("no overlapping pair/scene combinations found")
        return

    def block(g):
        return pd.Series({
            "pair_scenes": len(g),
            "mean_candidates": round(g["n_candidates"].mean(), 2),
            "median_corr_pearson": round(g["corr_pearson"].median(), 3),
            "median_corr_spearman": round(g["corr_spearman"].median(), 3),
            "top1_agreement_pct": round(100 * g["top1_agree"].mean(), 1),
            "pairwise_acc_pct": round(100 * g["pairwise_acc"].mean(), 1),
            "mean_len_diff_pct": round(g["len_diff_pct"].mean(), 2),
            "obs_cooling_captured_c": round(g["obs_drop_of_model_pick_c"].mean(), 3),
            "obs_cooling_available_c": round(g["obs_drop_available_c"].mean(), 3),
        })

    summary = pd.concat([ev.groupby("mode").apply(block),
                         block(ev).to_frame("all").T]).round(3)
    summary.to_csv(out / "observed_vs_predicted_summary.csv")
    log.info("\n%s", summary.to_string())
    log.info("\nTables -> %s", out)


if __name__ == "__main__":
    main()
