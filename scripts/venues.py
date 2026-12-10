"""Olympic-venue case study: where is the heat, and where would a cooler route help?

    python -m scripts.venues --origins 2 --addresses 0           # venues only
    python -m scripts.venues --origins 2 --addresses 100         # + sampled origins

Routes are generated towards announced LA28 competition venues that fall inside the
ECOSTRESS coverage box, from (a) random built-up points 0.8-3 km away, and (b) a pool of
randomly sampled origins across the basin, each routed to its nearest venue. Venue
coordinates are resolved with the OpenRouteService geocoder rather than typed in by hand,
and cached, so the list of names is the only thing taken on trust.

Two outputs:
  venue_heat.csv    observed June--July LST anomaly around each venue, with canopy, so the
                    venues most exposed to heat can be ranked independently of any routing
  venue_routes.csv  per trip-hour routing result, same schema as route_eval.csv

The evaluation window is June--July, matching the review request; August scenes are kept in
the training table but excluded from the observed anomaly reported here.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from shadewalk import model as M
from shadewalk.config import PROJECT_ROOT, load_config
from shadewalk.landcover import LandCover
from shadewalk.recommend import Recommender, summer_dates
from shadewalk.ecostress import find_granules
from shadewalk.routing import FreeRouteClient, ORSClient, haversine
from shadewalk.scoring import decide_with, scoring_settings

from scripts.evaluate_routes import EVAL_HOURS, QuotaExceeded, _copy, cached_candidates
from scripts.observed_vs_predicted import SceneLST

log = logging.getLogger(__name__)

# Hand-placed LA28 sites: venues the geocoder rejected, venues added to the plan after the
# first run, and the out-of-box sites (kept so the full list is documented in one place).
MANUAL_VENUES = PROJECT_ROOT / "data" / "la28_venues.csv"

# Announced LA28 competition and ceremony sites. Venues outside the ECOSTRESS box we
# downloaded (Long Beach, Anaheim, Carson, San Clemente, and the out-of-state football and
# canoe sites) cannot be evaluated here and are dropped automatically by the bbox filter.
VENUES = [
    "Los Angeles Memorial Coliseum",
    "BMO Stadium Los Angeles",
    "Galen Center Los Angeles",
    "Dedeaux Field Los Angeles",
    "Crypto.com Arena Los Angeles",
    "Peacock Theater Los Angeles",
    "Los Angeles Convention Center",
    "Dodger Stadium Los Angeles",
    "SoFi Stadium Inglewood",
    "Intuit Dome Inglewood",
    "Kia Forum Inglewood",
    "Rose Bowl Pasadena",
    "Pauley Pavilion Los Angeles",
    "Drake Stadium UCLA Los Angeles",
    "Riviera Country Club Pacific Palisades",
    "Sepulveda Basin Recreation Area Los Angeles",
    "Santa Monica Beach",
    "Venice Beach Los Angeles",
    "Exposition Park Los Angeles",
    "Griffith Park Los Angeles",
]


def geocode_venues(cfg, router, path):
    """Venue name -> (lon, lat), cached on disk so the geocoder is called once.

    The geocoder answers every query with *something*, and for a venue it does not know it
    returns a plausible-looking but wrong place (observed: "Peacock Theater" resolving to
    Westwood, "Griffith Park" to a point already claimed by another venue). Two cheap
    guards catch that: the returned label must contain the query's distinctive first word,
    and no two venues may resolve to the same coordinates.
    """
    if path.exists():
        return pd.read_csv(path)
    rows, seen = [], {}
    for name in VENUES:
        try:
            hits = router.suggest(name, cfg.bbox, size=3)
        except Exception as e:
            log.warning("  %-45s not geocoded (%s)", name, str(e)[:60])
            continue
        token = name.split()[0].lower()
        good = [h for h in hits if token in h[0].lower()]
        if not good:
            log.warning("  %-45s rejected: no match whose label contains %r (got %s)",
                        name, token, [h[0][:40] for h in hits[:2]])
            continue
        label, lon, lat = good[0]
        if not cfg.bbox.contains(np.array([lon]), np.array([lat]))[0]:
            log.info("  %-45s outside the ECOSTRESS box, skipped", name)
            continue
        key = (round(lon, 4), round(lat, 4))
        if key in seen:
            log.warning("  %-45s rejected: same coordinates as %s", name, seen[key])
            continue
        seen[key] = name
        rows.append({"venue": name, "geocoder_label": label,
                     "lon": round(lon, 6), "lat": round(lat, 6)})
        log.info("  %-45s %.4f, %.4f  (%s)", name, lon, lat, label[:48])
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def observed_heat(cfg, venues, lc, radius_m=350, months=(6, 7)):
    """Observed LST anomaly around each venue, per June--July scene.

    Sampled straight from the granule rasters rather than from the training table: that
    table keeps only 4000 pixels per scene, which leaves a handful of pixels near any one
    venue. Here every venue gets one value per scene that covers it.
    """
    pre = cfg["preprocess"]
    scene = (pd.read_csv(cfg.path("data", "dataset_csv"), usecols=["granule", "scene_mean_c", "date"])
               .groupby("granule")[["scene_mean_c", "date"]].first())
    keep = scene.index[pd.to_datetime(scene["date"]).dt.month.isin(months)]
    log.info("observed heat from %d June--July scenes", len(keep))

    # a small grid around the venue, one ECOSTRESS pixel apart
    step = 70.0 / 111_320
    off = np.arange(-2, 3) * step
    per_scene = []
    for g in find_granules(cfg.path("data", "ecostress_dir")):
        if g.key not in keep:
            continue
        try:
            sc = SceneLST(g, pre["keep_qc_values"], tuple(pre["lst_valid_range_c"]),
                          pre["max_lst_err_k"])
        except Exception:
            continue
        smean = float(scene.loc[g.key, "scene_mean_c"])
        for _, v in venues.iterrows():
            dlon, dlat = np.meshgrid(off / np.cos(np.radians(v["lat"])), off)
            lon, lat = v["lon"] + dlon.ravel(), v["lat"] + dlat.ravel()
            vals = sc.sample(lon, lat)
            vals = vals[np.isfinite(vals) & (haversine(v["lon"], v["lat"], lon, lat) <= radius_m)]
            if vals.size < 3:
                continue
            per_scene.append({"venue": v["venue"], "granule": g.key,
                              "obs_lst_c": float(vals.mean()),
                              "obs_dlst_c": float(vals.mean()) - smean})
    ps = pd.DataFrame(per_scene)
    cov = lc.features(venues["lon"].to_numpy(), venues["lat"].to_numpy())
    land = venues.assign(canopy_100m=np.round(cov["canopy_100m"], 2),
                         impervious_100m=np.round(cov["impervious_100m"], 2))
    if ps.empty:
        return land.assign(n_scenes=0, obs_dlst_c=np.nan, obs_lst_c=np.nan)
    agg = (ps.groupby("venue")
             .agg(n_scenes=("granule", "nunique"), obs_dlst_c=("obs_dlst_c", "mean"),
                  obs_dlst_sd=("obs_dlst_c", "std"), obs_lst_c=("obs_lst_c", "mean"))
             .round(3).reset_index())
    out = land[["venue", "canopy_100m", "impervious_100m"]].merge(agg, on="venue", how="left")
    return out.sort_values("obs_dlst_c", ascending=False)


def sample_origins(cfg, lc, rng, centre, n, min_km, max_km, tries=400):
    """Random built-up points within [min_km, max_km] of `centre`."""
    got = []
    for _ in range(tries):
        if len(got) >= n:
            break
        km = rng.uniform(min_km, max_km, 256)
        th = rng.uniform(0, 2 * np.pi, 256)
        lat = centre[1] + (km / 111.32) * np.sin(th)
        lon = centre[0] + (km / (111.32 * np.cos(np.radians(centre[1])))) * np.cos(th)
        inside = cfg.bbox.contains(lon, lat)
        f = lc.features(lon, lat)
        ok = np.nonzero(inside & np.isfinite(f["impervious_pct"]) & (f["impervious_pct"] > 10)
                        & np.isfinite(f["canopy_100m"]))[0]
        for i in ok:
            if len(got) < n:
                got.append((float(lon[i]), float(lat[i]), float(f["canopy_100m"][i])))
    return got


class CacheOnly:
    """Stand-in router for --offline: cached_candidates reads only `.cfg` before the cache."""

    def __init__(self, cfg):
        self.cfg = cfg["routing"]

    def candidates(self, start, end):
        raise RuntimeError("offline: no API calls")


def rebuild_lists(cfg, provider, venues_csv, pairs_csv):
    """Recreate venues.csv and the venue pair list from the route cache.

    Both files are git-ignored and were lost between machines. Everything the downstream
    scripts need survives elsewhere: trip number, design, venue, straight-line distance and
    origin canopy are in reports/tables/venue_routes.csv, and start/end points are the first
    and last coordinates of each cached route. The router snaps endpoints to the street
    network, so a venue's point becomes the street point its trips end on (a few metres from
    the original geocoded point) and is labelled as such.
    """
    tables = cfg.path("reports", "tables_dir")
    src = tables / "venue_routes.csv"
    if not src.exists():
        src = tables / "venue_routes_filtered.csv"
    vr = (pd.read_csv(src).drop_duplicates("pair")
            [["pair", "kind", "venue", "straight_km", "mean_canopy_100m"]].sort_values("pair"))
    cache = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes" / provider / "venues"
    rows = []
    for _, p in vr.iterrows():
        f = cache / f"pair_{int(p['pair']):04d}.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        if d.get("error") or not d.get("routes"):
            log.warning("  pair %d: no cached route, dropped", p["pair"])
            continue
        c = d["routes"][0]["coords"]
        rows.append({"pair": int(p["pair"]), "kind": p["kind"], "venue": p["venue"],
                     "start_lon": c[0][0], "start_lat": c[0][1],
                     "end_lon": c[-1][0], "end_lat": c[-1][1],
                     "straight_km": p["straight_km"], "mean_canopy_100m": p["mean_canopy_100m"]})
    pairs = pd.DataFrame(rows)
    ends = pairs.round({"end_lon": 6, "end_lat": 6})
    venues = (ends.groupby("venue")[["end_lon", "end_lat"]]
                  .agg(lambda s: s.mode().iloc[0]).reset_index()
                  .rename(columns={"end_lon": "lon", "end_lat": "lat"}))
    venues.insert(1, "geocoder_label", "rebuilt from route cache (street-snapped endpoint)")
    venues.to_csv(venues_csv, index=False)
    pairs.to_csv(pairs_csv, index=False)
    log.info("rebuilt %d venues and %d trips from %s and the route cache",
             len(venues), len(pairs), src.name)


def merge_manual_venues(venues, path, bbox, min_sep_m=100.0):
    """Add hand-placed venues (data/la28_venues.csv) to the geocoded list.

    A row is used only if it is marked verified=yes (someone checked the point on a map),
    has coordinates inside the study box, and is neither already in the list by name nor
    within `min_sep_m` of a venue that is. Everything skipped is logged with the reason,
    so the venue count in the paper can be traced back to this file.
    """
    if not path.exists():
        log.warning("manual venue file %s not found", path)
        return venues
    m = pd.read_csv(path)
    out = venues.copy()
    for _, r in m.iterrows():
        name = r["venue"]
        if name in set(out["venue"]):
            continue                                   # a geocoded venue, documented only
        why = None
        if str(r.get("verified", "")).strip().lower() not in ("yes", "true", "1"):
            why = "not verified"
        elif not (np.isfinite(r.get("lon", np.nan)) and np.isfinite(r.get("lat", np.nan))):
            why = "no coordinates"
        elif not bbox.contains(np.array([r["lon"]]), np.array([r["lat"]]))[0]:
            why = "outside the ECOSTRESS box"
        elif len(out) and np.min(haversine(r["lon"], r["lat"], out["lon"].to_numpy(float),
                                           out["lat"].to_numpy(float))) < min_sep_m:
            why = f"within {min_sep_m:.0f} m of an existing venue"
        if why:
            log.info("  manual %-40s skipped: %s", name, why)
            continue
        out = pd.concat([out, pd.DataFrame([{"venue": name, "geocoder_label": "manual",
                                             "lon": float(r["lon"]), "lat": float(r["lat"])}])],
                        ignore_index=True)
        log.info("  manual %-40s added (%.4f, %.4f)", name, r["lon"], r["lat"])
    return out


def top_up_pairs(cfg, lc, pairs, venues, min_trips, min_km=0.8, max_km=3.0):
    """Append near-venue trips until every venue has at least `min_trips`.

    The sampled-origin design assigns each random origin to its *nearest* venue, so venues
    in dense clusters (Downtown, Inglewood) collect many trips and isolated ones almost
    none. Topping up gives every venue a floor, which is what per-venue statements need.
    New rows get new pair indices after the existing ones, so cached routes stay valid.
    """
    counts = pairs["venue"].value_counts() if len(pairs) else pd.Series(dtype=int)
    rng = np.random.default_rng([int(cfg["preprocess"]["random_seed"]), 28, len(pairs)])
    rows, nxt = [], (int(pairs["pair"].max()) + 1) if len(pairs) else 0
    for _, v in venues.iterrows():
        need = min_trips - int(counts.get(v["venue"], 0))
        if need <= 0:
            continue
        for lon, lat, can in sample_origins(cfg, lc, rng, (v["lon"], v["lat"]), need,
                                            min_km, max_km):
            rows.append({"pair": nxt, "kind": "top-up", "venue": v["venue"],
                         "start_lon": lon, "start_lat": lat,
                         "end_lon": v["lon"], "end_lat": v["lat"],
                         "straight_km": round(haversine(lon, lat, v["lon"], v["lat"]) / 1000, 3),
                         "mean_canopy_100m": round(can, 2)})
            nxt += 1
    return pd.concat([pairs, pd.DataFrame(rows)], ignore_index=True) if rows else pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--origins", type=int, default=2, help="sampled origins per venue")
    ap.add_argument("--addresses", type=int, default=0,
                    help="extra origins sampled across the basin, routed to the nearest venue")
    ap.add_argument("--candidates", type=int, default=8, help="candidate cap per trip")
    ap.add_argument("--sleep", type=float, default=1.6)
    ap.add_argument("--provider", choices=["ors", "freeroute"], default="freeroute")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--manual-venues", default=str(MANUAL_VENUES),
                    help="CSV of hand-placed venues; only rows with verified=yes inside the "
                         "box are added ('' to disable)")
    ap.add_argument("--rebuild-lists", action="store_true",
                    help="recreate venues.csv and the venue pair list from the route cache "
                         "and reports/tables/venue_routes.csv (they are not in git)")
    ap.add_argument("--min-trips-per-venue", type=int, default=0,
                    help="append near-venue trips until every venue has at least this many "
                         "(new trips need API calls; the existing pair indices are kept)")
    ap.add_argument("--filtered", action="store_true",
                    help="apply the legacy filters (config scoring_filtered) and write "
                         "tables with a _filtered suffix")
    ap.add_argument("--model", choices=["base", "v2"], default="base",
                    help="v2 = the 20-feature model, averaged over cached summer dates; "
                         "writes tables with a _v2 suffix and leaves venue_heat.csv alone")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    dates = None
    if args.model == "v2":
        cfg["model"]["path"] = cfg["model"]["v2_path"]
        dates = summer_dates(cfg, cfg["model"].get("v2_eval_date_step", 7))
    # More alternatives than the five used earlier: the review asked for a fuller option
    # set, and extra perpendicular offsets are the only knob that produces genuinely
    # different corridors rather than near-duplicates.
    cfg["routing"]["via_offsets"] = [0.15, -0.15, 0.25, -0.25, 0.35, -0.35, 0.5, -0.5]
    cfg["routing"]["max_candidates"] = args.candidates

    tables = cfg.path("reports", "tables_dir")
    base = cfg.path("data", "dataset_csv").parent
    cache = base.parent / "cache" / "routes" / args.provider / "venues"
    cache.mkdir(parents=True, exist_ok=True)
    # an offline run never calls an API, so it must not demand a key
    if args.offline:
        router = CacheOnly(cfg)
    else:
        router = ORSClient(cfg) if args.provider == "ors" else FreeRouteClient(cfg)

    venues_csv = base / "venues.csv"
    pairs_path = base / f"venue_pairs_{args.provider}.csv"
    if args.rebuild_lists:
        rebuild_lists(cfg, args.provider, venues_csv, pairs_path)
    # freeroute has no geocoding endpoint; ORS is only needed if the venue list is not cached
    venues = geocode_venues(cfg, None if venues_csv.exists() else ORSClient(cfg), venues_csv)
    log.info("%d geocoded venues inside the box", len(venues))
    if args.manual_venues:
        venues = merge_manual_venues(venues, Path(args.manual_venues), cfg.bbox)
    lc = LandCover.from_config(cfg)
    heat = observed_heat(cfg, venues, lc)
    if args.model == "base":  # observed only, so identical under any model
        heat.to_csv(tables / "venue_heat.csv", index=False)
    log.info("\n%s", heat.to_string(index=False))

    rng = np.random.default_rng(cfg["preprocess"]["random_seed"])
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path)
    else:
        rows = []
        for _, v in venues.iterrows():
            for lon, lat, can in sample_origins(cfg, lc, rng, (v["lon"], v["lat"]),
                                                args.origins, 0.8, 3.0):
                rows.append({"pair": len(rows), "kind": "near-venue", "venue": v["venue"],
                             "start_lon": lon, "start_lat": lat,
                             "end_lon": v["lon"], "end_lat": v["lat"],
                             "straight_km": round(haversine(lon, lat, v["lon"], v["lat"]) / 1000, 3),
                             "mean_canopy_100m": round(can, 2)})
        if args.addresses:
            b = cfg.bbox
            pool = []
            while len(pool) < args.addresses:
                lon = rng.uniform(b.min_lon, b.max_lon, 4096)
                lat = rng.uniform(b.min_lat, b.max_lat, 4096)
                f = lc.features(lon, lat)
                ok = np.nonzero(np.isfinite(f["impervious_pct"]) & (f["impervious_pct"] > 10)
                                & np.isfinite(f["canopy_100m"]))[0]
                for i in ok:
                    d = haversine(lon[i], lat[i], venues["lon"].to_numpy(), venues["lat"].to_numpy())
                    j = int(np.argmin(d))
                    if 800 <= d[j] <= 3000 and len(pool) < args.addresses:
                        pool.append((float(lon[i]), float(lat[i]), float(f["canopy_100m"][i]), j,
                                     float(d[j])))
            for lon, lat, can, j, d in pool:
                v = venues.iloc[j]
                rows.append({"pair": len(rows), "kind": "sampled-origin", "venue": v["venue"],
                             "start_lon": lon, "start_lat": lat,
                             "end_lon": v["lon"], "end_lat": v["lat"],
                             "straight_km": round(d / 1000, 3), "mean_canopy_100m": round(can, 2)})
        pairs = pd.DataFrame(rows)
        pairs.to_csv(pairs_path, index=False)
    if args.min_trips_per_venue:
        before = len(pairs)
        pairs = top_up_pairs(cfg, lc, pairs, venues, args.min_trips_per_venue)
        if len(pairs) > before:
            # appended, never renumbered: the cache key is the pair index
            pairs.to_csv(pairs_path, index=False)
            log.info("topped up %d trips so every venue has >= %d", len(pairs) - before,
                     args.min_trips_per_venue)
    log.info("%d trips (%s)", len(pairs), pairs["kind"].value_counts().to_dict())

    rec = Recommender(cfg, M.load(cfg), router, lc, dates=dates)
    sc = scoring_settings(cfg, args.filtered)
    sfx = ("_filtered" if args.filtered else "") + ("_v2" if args.model == "v2" else "")
    rows, ranked, failed = [], [], 0
    # progress is saved every few trips so a crash or reboot resumes instead of restarting
    partial = tables / f".venue_partial{sfx}.pkl"
    done = set()
    if partial.exists():
        rows, ranked, failed = pd.read_pickle(partial)
        done = {r["pair"] for r in rows}
        log.info("resuming: %d trips already scored", len(done))
    for i, (_, p) in enumerate(pairs.iterrows()):
        if int(p["pair"]) in done:
            continue
        if i % 3 == 0:
            pd.to_pickle((rows, ranked, failed), partial)
        try:
            routes = cached_candidates(router, p, cache, args.sleep, args.offline)
        except QuotaExceeded as e:
            log.warning("quota exhausted at trip %d: %s -- rerun later, cache is kept",
                        int(p["pair"]), str(e)[:120])
            break
        if not routes or len(routes) < 2:
            failed += 1
            continue
        for hour in EVAL_HOURS:
            stats = [rec._stats(r, hour, use_model=True) for r in routes]
            d = decide_with([s for s in map(_copy, stats)], sc)
            short, best = d.shortest, d.chosen
            elig = [s for s in d.ranked if s.eligible]
            rows.append({"pair": int(p["pair"]), "kind": p["kind"], "venue": p["venue"],
                         "hour": hour, "n_candidates": len(routes), "n_eligible": len(elig),
                         "mean_canopy_100m": p["mean_canopy_100m"],
                         "straight_km": p["straight_km"],
                         "shortest_m": round(short.distance_m), "chosen_m": round(best.distance_m),
                         "detour_pct": round(100 * (best.distance_m / short.distance_m - 1), 2),
                         "mean_drop_c": round(short.mean_lst_c - best.mean_lst_c, 3),
                         "shade_gain_pct": round(best.shade_pct - short.shade_pct, 3),
                         "changed": best.name != short.name,
                         "best_available_drop_c": round(
                             short.mean_lst_c - min(s.mean_lst_c for s in stats), 3),
                         "best_eligible_drop_c": round(
                             short.mean_lst_c - min(s.mean_lst_c for s in elig), 3)})
            for rank, s in enumerate(d.ranked, 1):
                ranked.append({"pair": int(p["pair"]), "venue": p["venue"], "hour": hour,
                               "rank": rank, "route": s.name, "distance_m": round(s.distance_m),
                               "detour_pct": round(100 * (s.distance_m / short.distance_m - 1), 2),
                               "mean_lst_c": round(s.mean_lst_c, 3),
                               "shade_pct": round(s.shade_pct, 2),
                               "score": None if s.score is None else round(s.score, 4),
                               "status": ("shortest" if s.name == short.name else
                                          "chosen" if s.name == best.name else
                                          "too long" if not s.eligible else "ok")})
        if len(rows) % 90 == 0:
            log.info("  %d trip-hours scored", len(rows))
    lc.close()
    pd.to_pickle((rows, ranked, failed), partial)

    ev = pd.DataFrame(rows)
    ev.to_csv(tables / f"venue_routes{sfx}.csv", index=False)
    pd.DataFrame(ranked).to_csv(tables / f"venue_ranked{sfx}.csv", index=False)
    if ev.empty:
        log.warning("nothing scored (%d unroutable)", failed)
        return
    by_venue = (ev.groupby("venue")
                  .agg(trip_hours=("pair", "count"), candidates=("n_candidates", "mean"),
                       canopy=("mean_canopy_100m", "mean"),
                       available=("best_available_drop_c", "mean"),
                       eligible_available=("best_eligible_drop_c", "mean"),
                       cooling=("mean_drop_c", "mean"), changed=("changed", "mean"))
                  .round(3).reset_index())
    by_venue = by_venue.merge(heat[["venue", "obs_dlst_c", "n_scenes", "canopy_100m"]], on="venue", how="left")
    by_venue.to_csv(tables / f"venue_summary{sfx}.csv", index=False)
    log.info("\n%s", by_venue.sort_values("obs_dlst_c", ascending=False).to_string(index=False))
    log.info("\n%d trips unroutable; tables -> %s", failed, tables)
    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
