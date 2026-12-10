"""End-to-end test: search the whole walk network on the *model's* heat, then judge the route it
finds on the *satellite's* heat.

scripts.coolest_routes searches the OpenStreetMap walk network on observed heat: an oracle
that shows how much cooling exists. scripts.observed_vs_predicted checks the model's pick
among a routing service's few candidates. Neither tests the system a walker would actually
use, which has to find a route on a day the satellite never saw. This script does:

  1. per trip, the same walk network and edge sample points as scripts.coolest_routes;
  2. observed heat at every point: the June-July composite of within-scene anomalies (the
     oracle surface, identical to scripts.coolest_routes);
  3. predicted heat at every point: the 20-feature model, averaged over the same overpasses
     (each with its own date, hour and weather). By default the forest is refit without any
     training pixel inside any trip's search area, so the model has never seen these streets;
  4. the same heat-penalised network search run twice, once on each surface;
  5. at each detour cap, the model's coolest route is scored on the observed surface, next to
     the oracle's coolest route and the routing service's candidates (picked by the model).

    python -m scripts.model_network_search                 # spatially held-out v2 forest
    python -m scripts.model_network_search --shipped       # the shipped rf_v2 (in-sample)
    python -m scripts.model_network_search --limit 5       # quick test
    python -m scripts.model_network_search --every 4       # every 4th trip (20 of 80)

Writes reports/tables/model_network_search{_shipped}.csv (one row per trip x cap) and
model_network_search_summary{_shipped}.csv.
"""
import argparse
import os
import logging
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from shadewalk import feature_groups as fg
from shadewalk import model as M
from shadewalk.config import load_config
from shadewalk.dataset import load_table
from shadewalk.graph_routing import WalkGraph, coolest_paths, fetch_osm, trip_bbox
from shadewalk.landcover import LandCover
from shadewalk.routing import densify, haversine

from scripts.coolest_routes import (EDGE_SPACING_M, MAX_SNAP_M, _route_heat, composite,
                                    load_trips, osm_cache)

log = logging.getLogger(__name__)
CAPS = (1.1, 1.3, 1.5, 2.0)


def v2_config(cfg):
    import json
    cfg["model"]["path"] = cfg["model"]["v2_path"]
    groups = json.loads(cfg.path("model", "metrics_path").with_name("metrics_v2.json").read_text())["groups"]
    cfg["features"]["groups"] = groups
    return groups


def heldout_forest(cfg, features, target_col, boxes):
    """The shipped forest's settings, refit without any training pixel inside a trip box."""
    tab = load_table(cfg)
    inside = np.zeros(len(tab), bool)
    for s, w, n, e in boxes:
        inside |= (tab["lat"].between(s, n) & tab["lon"].between(w, e)).to_numpy()
    log.info("spatial hold-out: dropping %d of %d training rows (%.1f %%) inside trip areas",
             inside.sum(), len(tab), 100 * inside.mean())
    m = cfg["model"]
    tr = tab[~inside]
    return RandomForestRegressor(
        n_estimators=m["n_estimators"], min_samples_leaf=m["min_samples_leaf"],
        max_depth=m.get("max_depth"), max_features=m["max_features"], n_jobs=-1,
        random_state=cfg["preprocess"]["random_seed"]).fit(tr[features], tr[target_col])


def predict_surface(cfg, model, features, groups, lon, lat, settings, chunk=100_000, cache=None):
    """Mean predicted anomaly at each point over `settings` [(date, local hour)].

    With `cache` (a directory), each finished chunk is saved there and reused on a rerun,
    so an interrupted run resumes instead of starting over."""
    lc = LandCover.from_config(cfg)
    tz = ZoneInfo(cfg["timezone"])
    static_groups = [g for g in groups if g not in ("base", "airtemp_x", "terrain")]
    time_groups = [g for g in groups if g in ("airtemp_x", "terrain")]
    out = np.zeros(len(lon))
    sub = int(os.environ.get("SHADEWALK_SUBCHUNK", chunk))   # smaller saves, same chunk files
    for a0 in range(0, len(lon), chunk):
        b0 = min(a0 + chunk, len(lon))
        cf0 = cache / f"pred_{a0}_{b0}.npy" if cache else None
        if cf0 is not None and cf0.exists():
            out[a0:b0] = np.load(cf0)
            continue
        for a in range(a0, b0, sub):
            b = min(a + sub, b0)
            cf = cache / f"pred_{a}_{b}.npy" if cache and (a, b) != (a0, b0) else cf0
            if cf is not None and cf.exists():
                out[a:b] = np.load(cf)
                continue
            _predict_chunk(lc, tz, cfg, model, features, static_groups, time_groups,
                           lon, lat, settings, a, b, out)
            if cf is not None:
                np.save(cf, out[a:b])
            log.info("  predicted %d/%d points", b, len(lon))
        if cf0 is not None and not cf0.exists():
            np.save(cf0, out[a0:b0])
    lc.close()
    return out


def _predict_chunk(lc, tz, cfg, model, features, static_groups, time_groups,
                   lon, lat, settings, a, b, out):
        f = lc.features(lon[a:b], lat[a:b])
        base = pd.DataFrame({"lat": lat[a:b], "lon": lon[a:b]})
        for k, v in f.items():
            fill = float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
            base[k] = np.nan_to_num(v, nan=fill)
        base = fg.add_groups(base, cfg, static_groups)
        acc = np.zeros(b - a)
        for d, hour in settings:
            x = base.copy()
            x["hour"] = hour
            local = datetime.combine(d, time(0), tz) + timedelta(hours=float(hour))
            x["time_utc"] = pd.Timestamp(local).tz_convert("UTC")
            x = fg.add_groups(x, cfg, time_groups)
            acc += model.predict(x[features])
        out[a:b] = acc / len(settings)


def path_mean(g, nodes, heat):
    key = getattr(g, "_edge_key", None)
    if key is None:
        key = {}
        for k, (x, y) in enumerate(zip(g.u, g.v)):
            key[(x, y)] = k
            key[(y, x)] = k
        g._edge_key = key
    es = np.asarray([key[(a, b)] for a, b in zip(nodes[:-1], nodes[1:])], int)
    L = g.length_m[es]
    return float((L * heat[es]).sum() / L.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--provider", default="freeroute")
    ap.add_argument("--months", type=int, nargs="+", default=[6, 7])
    ap.add_argument("--shipped", action="store_true", help="use the shipped rf_v2 (in-sample)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th trip (a spread subsample)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    out_dir = cfg.path("reports", "tables_dir")
    groups = v2_config(cfg)
    spacing = cfg["routing"]["sample_spacing_m"]
    trips = load_trips(cfg, args.provider)[::args.every][:args.limit]

    # 1. graphs and points (edges + routing-service candidates), as in coolest_routes
    graphs, chunks, offset = [], [], 0
    for t in trips:
        g = WalkGraph.from_overpass(fetch_osm(trip_bbox(t["start"], t["end"]), osm_cache(cfg)))
        if len(g.u) == 0:
            graphs.append(None)
            continue
        elon, elat, eidx = g.edge_sample_points(EDGE_SPACING_M)
        ors_pts = [densify([tuple(c) for c in coords], spacing) for coords, _ in t["ors"]]
        lon = np.concatenate([elon] + [p[:, 0] for p in ors_pts])
        lat = np.concatenate([elat] + [p[:, 1] for p in ors_pts])
        graphs.append({"g": g, "eidx": eidx, "n_edge": len(elon),
                       "ors_sizes": [len(p) for p in ors_pts], "slice": (offset, offset + len(lon))})
        chunks.append((lon, lat))
        offset += len(lon)
    lon = np.concatenate([c[0] for c in chunks])
    lat = np.concatenate([c[1] for c in chunks])
    log.info("%d trips, %d sample points", len(trips), len(lon))

    # 2. observed composite, and the overpasses it averages
    sfx = ("_shipped" if args.shipped else "") + (f"_every{args.every}" if args.every > 1 else "")
    cache = cfg.path("data", "dataset_csv").parent / f"mns_cache{sfx}_{len(lon)}"
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "obs.npy").exists():
        obs = np.load(cache / "obs.npy")
        scenes = pd.read_csv(cache / "scenes.csv")
    else:
        obs, _, scenes = composite(cfg, lon, lat, args.months)
        np.save(cache / "obs.npy", obs)
        scenes[["date", "hour"]].to_csv(cache / "scenes.csv", index=False)
    settings = sorted({(date.fromisoformat(d), float(h)) for d, h in zip(scenes["date"], scenes["hour"])})
    log.info("model averaged over %d overpass settings", len(settings))

    # 3. predicted surface
    shipped, features, target = M.load(cfg)
    if args.shipped:
        model = shipped
    else:
        import joblib
        fp = cache / "heldout_forest.joblib"      # reused on a resumed run (fixed seed, same fit)
        if fp.exists():
            model = joblib.load(fp)
        else:
            model = heldout_forest(cfg, features, M.TARGETS[target],
                                   [trip_bbox(t["start"], t["end"]) for t in trips])
            joblib.dump(model, fp)
    model.n_jobs = int(os.environ.get("SHADEWALK_N_JOBS", -1))   # fewer cores = cooler laptop
    pred = predict_surface(cfg, model, features, groups, lon, lat, settings, cache=cache)

    # 4-5. search both surfaces; judge everything on the observed one
    rows = []
    for t, gd in zip(trips, graphs):
        base = {k: t[k] for k in ("mode", "pair", "stratum")}
        if gd is None:
            continue
        g, (a, b) = gd["g"], gd["slice"]
        o, p = obs[a:b], pred[a:b]
        g.set_heat_from_points(o[:gd["n_edge"]], gd["eidx"])
        h_obs = g.heat.copy()
        comp = np.where(g.largest_component_mask())[0]

        def snap(pt):
            d = haversine(pt[0], pt[1], g.lon[comp], g.lat[comp])
            i = int(np.argmin(d))
            return int(comp[i]), float(d[i])
        (src, ds), (dst, dd) = snap(t["start"]), snap(t["end"])
        if max(ds, dd) > MAX_SNAP_M or src == dst:
            continue
        oracle = coolest_paths(g, src, dst)
        g.set_heat_from_points(p[:gd["n_edge"]], gd["eidx"])
        h_pred = g.heat.copy()
        found = coolest_paths(g, src, dst)
        if not oracle or not found:
            continue
        short = oracle[0]                                   # lam = 0: the same shortest path
        s_obs = path_mean(g, short.nodes, h_obs)

        # routing-service candidates on both surfaces
        oo, pp, k = o[gd["n_edge"]:], p[gd["n_edge"]:], 0
        ors = []
        for (coords, dist), n in zip(t["ors"], gd["ors_sizes"]):
            ors.append((dist, _route_heat(oo[k:k + n]), float(np.mean(pp[k:k + n]))))
            k += n
        ors_short = min(ors, key=lambda x: x[0])

        for cap in CAPS:
            lim = cap * short.length_m + 1e-6
            best_o = min((q for q in oracle if q.length_m <= lim), key=lambda q: q.mean_heat_c)
            best_m = min((q for q in found if q.length_m <= lim), key=lambda q: q.mean_heat_c)
            m_obs = path_mean(g, best_m.nodes, h_obs)
            el = [r for r in ors if r[0] <= cap * ors_short[0] + 1e-6 and np.isfinite(r[1])]
            row = {**base, "cap": cap,
                   "oracle_cooling_c": round(s_obs - best_o.mean_heat_c, 3),
                   "oracle_detour": round(best_o.length_m / short.length_m, 3),
                   "model_net_cooling_c": round(s_obs - m_obs, 3),
                   "model_net_detour": round(best_m.length_m / short.length_m, 3),
                   "model_net_predicted_cooling_c": round(path_mean(g, short.nodes, h_pred)
                                                          - best_m.mean_heat_c, 3)}
            if el and np.isfinite(ors_short[1]):
                pick = min(el, key=lambda r: r[2])
                row["model_ors_cooling_c"] = round(ors_short[1] - pick[1], 3)
                row["oracle_ors_cooling_c"] = round(ors_short[1] - min(r[1] for r in el), 3)
            rows.append(row)

    ev = pd.DataFrame(rows)
    ev.to_csv(out_dir / f"model_network_search{sfx}.csv", index=False)
    cols = ["oracle_cooling_c", "model_net_cooling_c", "model_ors_cooling_c", "oracle_ors_cooling_c"]
    summ = ev.groupby("cap")[cols].agg(["mean", "median"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["trips"] = ev.groupby("cap").size()
    summ["model_net_share_of_oracle_pct"] = (100 * ev.groupby("cap")["model_net_cooling_c"].sum()
                                             / ev.groupby("cap")["oracle_cooling_c"].sum()).round(1)
    summ["model_ors_share_of_oracle_pct"] = (100 * ev.groupby("cap")["model_ors_cooling_c"].sum()
                                             / ev.groupby("cap")["oracle_cooling_c"].sum()).round(1)
    summ["model_net_hotter_than_shortest_pct"] = (100 * (ev["model_net_cooling_c"] < 0)
                                                  .groupby(ev["cap"]).mean()).round(1)
    summ.to_csv(out_dir / f"model_network_search_summary{sfx}.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        log.info("\n%s", summ.T.to_string())


if __name__ == "__main__":
    main()
