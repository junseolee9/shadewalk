"""Olympic venues on the *observed* June--July surface: route exposure, hotspots, priorities.

    python -m scripts.venue_exposure                   # June-July, every cached venue trip
    python -m scripts.venue_exposure --cap 1.3 --hot 1.0 --routable 0.5

scripts.venues ranks venues by the observed anomaly in a disc around each venue point and
scores the routes with the *model*. This script answers the remaining case-study questions
from the satellite alone, so it does not depend on the model at all:

  * which routes carry the most heat exposure (per candidate and per trip),
  * where along the default (shortest) approaches the heat concentrates (hotspots),
  * which venues need shade infrastructure and which could be helped by routing,
  * what the trip sample is, per venue, so it is clear which statements it supports.

Heat on a route is the observed within-scene LST anomaly (scene mean subtracted, the
model's target), averaged per 50 m sample point over every June--July daytime scene that
observed it (at least two scenes per point; see scripts.coolest_routes.composite). It is a
*surface* temperature relative to that afternoon's LA average, not air temperature: see the
limits section of the paper before reading it as pedestrian heat stress.

Writes, under reports/tables:
  venue_route_exposure.csv   every candidate route: mean anomaly, hot share, excess heat dose
  venue_trip_exposure.csv    per trip: the shortest route against the coolest within the cap
  venue_hotspots.csv         hottest 200 m stretches on the shortest approaches, de-duplicated
  venue_priority.csv         per venue: approach heat, reachable cooling, intervention class
  venue_sampling.csv         per venue: trips by design, distance and canopy at the origin
and reports/figures/venue_priority.png.
"""
import argparse
import json
import logging

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from shadewalk.config import load_config  # noqa: E402
from shadewalk.landcover import LandCover  # noqa: E402
from shadewalk.routing import densify, haversine  # noqa: E402

log = logging.getLogger(__name__)

WALK_M_PER_MIN = 80.0      # ~4.8 km/h
MIN_VALID_SHARE = 0.6      # a route needs this share of observed sample points
HOT_POINT_C = 2.0          # a sample point counts as "hot" above this anomaly
LOW_SAMPLE_TRIPS = 5       # fewer trips than this: no per-venue claim


# ------------------------------------------------------------------ pure helpers

def route_metrics(vals, spacing_m, hot_point_c=HOT_POINT_C, min_valid=MIN_VALID_SHARE):
    """Exposure of one route from its per-point observed anomalies (NaN = unobserved)."""
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    share = float(ok.mean()) if v.size else 0.0
    if share < min_valid:
        return {"valid_share": round(share, 3), "mean_dlst_c": np.nan, "hot_share": np.nan,
                "excess_degmin": np.nan}
    minutes_per_point = spacing_m / WALK_M_PER_MIN
    pos = np.clip(v[ok], 0, None)
    return {"valid_share": round(share, 3),
            "mean_dlst_c": round(float(v[ok].mean()), 3),
            "hot_share": round(float((v[ok] > hot_point_c).mean()), 3),
            # degC above the scene mean, summed over the walking minutes, scaled up for
            # unobserved points so a partly-observed route is not flattered
            "excess_degmin": round(float(pos.sum() * minutes_per_point / share), 2)}


def hottest_window(vals, window):
    """(start index, mean) of the hottest run of `window` consecutive points.

    A window counts only if at least half of its points are observed. Returns
    (None, nan) when no window qualifies.
    """
    v = np.asarray(vals, float)
    if v.size < window:
        window = v.size
    if window == 0:
        return None, np.nan
    best_i, best = None, -np.inf
    for i in range(v.size - window + 1):
        w = v[i:i + window]
        if np.isfinite(w).sum() * 2 < window:
            continue
        m = float(np.nanmean(w))
        if m > best:
            best_i, best = i, m
    return (best_i, best) if best_i is not None else (None, np.nan)


def classify(approach_c, reachable_c, hot_c=1.0, routable_c=0.5):
    """Intervention class of a venue from its approach heat and the cooling a route offers."""
    if not np.isfinite(approach_c):
        return "no data"
    if approach_c < hot_c:
        return "lower priority"
    if np.isfinite(reachable_c) and reachable_c >= routable_c:
        return "cool-route wayfinding + shade"
    return "shade infrastructure"


def trip_summary(routes, cap):
    """Shortest candidate against the coolest observed candidate within `cap` x shortest."""
    r = routes.dropna(subset=["mean_dlst_c"])
    if len(r) < 1:
        return None
    short = routes.loc[routes["distance_m"].idxmin()]
    if not np.isfinite(short["mean_dlst_c"]):
        return None
    lim = short["distance_m"] * cap if cap else np.inf
    within = r[r["distance_m"] <= lim]
    cool = within.loc[within["mean_dlst_c"].idxmin()]
    anyc = r.loc[r["mean_dlst_c"].idxmin()]
    return {"n_candidates": len(routes), "n_observed": len(r),
            "shortest_route": short["route"], "shortest_m": round(short["distance_m"]),
            "shortest_dlst_c": short["mean_dlst_c"], "shortest_hot_share": short["hot_share"],
            "shortest_excess_degmin": short["excess_degmin"],
            "coolest_route": cool["route"], "coolest_m": round(cool["distance_m"]),
            "coolest_dlst_c": cool["mean_dlst_c"],
            "reachable_cooling_c": round(float(short["mean_dlst_c"] - cool["mean_dlst_c"]), 3),
            "detour_pct": round(100 * (cool["distance_m"] / short["distance_m"] - 1), 1),
            "uncapped_cooling_c": round(float(short["mean_dlst_c"] - anyc["mean_dlst_c"]), 3),
            "uncapped_detour_pct": round(100 * (anyc["distance_m"] / short["distance_m"] - 1), 1)}


# ------------------------------------------------------------------ main

def load_trips(cfg, provider, cap):
    base = cfg.path("data", "dataset_csv").parent
    pairs = pd.read_csv(base / f"venue_pairs_{provider}.csv")
    cache = base.parent / "cache" / "routes" / provider / "venues"
    trips = []
    for _, p in pairs.iterrows():
        f = cache / f"pair_{int(p['pair']):04d}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if d.get("error") or not d.get("routes"):
            continue
        rs = d["routes"][:cap] if cap else d["routes"]
        trips.append((p, [(r["name"], r["coords"], float(r["distance_m"])) for r in rs]))
    return pairs, trips


def figure(pri, path, hot_c, routable_c):
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    colors = {"shade infrastructure": "#c0392b", "cool-route wayfinding + shade": "#e67e22",
              "lower priority": "#2e86c1", "no data": "#999999"}
    for cls, g in pri.groupby("priority_class"):
        ax.scatter(g["approach_dlst_c"], g["reachable_cooling_c"], s=20 + 12 * g["trips"],
                   color=colors.get(cls, "#999999"), alpha=0.8, edgecolors="white",
                   label=cls)
    for _, r in pri.iterrows():
        if np.isfinite(r["approach_dlst_c"]) and np.isfinite(r["reachable_cooling_c"]):
            name = r["venue"].replace(" Los Angeles", "").replace(" Pacific Palisades", "")
            ax.annotate(name + (" *" if r["low_sample"] else ""),
                        (r["approach_dlst_c"], r["reachable_cooling_c"]),
                        fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.axvline(hot_c, color="#777777", lw=1, ls=":")
    ax.axhline(routable_c, color="#777777", lw=1, ls=":")
    ax.set_xlabel("observed June–July anomaly on the shortest approach (°C)")
    ax.set_ylabel("observed cooling reachable within the detour cap (°C)")
    ax.set_title("Where to shade and where to reroute\n"
                 "(bubble = trips; * = fewer than %d trips, no per-venue claim)" % LOW_SAMPLE_TRIPS,
                 fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    from scripts.coolest_routes import composite

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--provider", choices=["ors", "freeroute"], default="freeroute")
    ap.add_argument("--months", type=int, nargs="+", default=[6, 7])
    ap.add_argument("--candidates", type=int, default=8, help="candidate cap per trip")
    ap.add_argument("--cap", type=float, default=1.3,
                    help="detour cap for 'reachable' cooling (0 = none)")
    ap.add_argument("--hot", type=float, default=1.0,
                    help="degC: approach anomaly above which a venue is a heat priority")
    ap.add_argument("--routable", type=float, default=0.5,
                    help="degC: reachable cooling above which rerouting is worth signposting")
    ap.add_argument("--hotspot-m", type=float, default=200.0)
    ap.add_argument("--top-hotspots", type=int, default=40)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    tables, figs = cfg.path("reports", "tables_dir"), cfg.path("reports", "figures_dir")
    spacing = cfg["routing"]["sample_spacing_m"]
    cap = args.cap or None

    pairs, trips = load_trips(cfg, args.provider, args.candidates)
    log.info("%d venue trips with cached routes (of %d in the pair list)", len(trips), len(pairs))

    # every sample point of every candidate, so each granule is read once
    pts, index = [], []
    for ti, (_, rs) in enumerate(trips):
        for ri, (_, coords, _) in enumerate(rs):
            xy = densify([tuple(c) for c in coords], spacing)
            index.append((ti, ri, len(pts), len(pts) + len(xy)))
            pts.extend(xy.tolist())
    pts = np.asarray(pts)
    log.info("%d sample points", len(pts))
    vals, nscene, scenes = composite(cfg, pts[:, 0], pts[:, 1], tuple(args.months))
    log.info("%d scenes used; %.1f %% of points observed in >= 2 scenes",
             len(scenes), 100 * np.isfinite(vals).mean())

    lc = LandCover.from_config(cfg)
    canopy = np.nan_to_num(lc.features(pts[:, 0], pts[:, 1])["canopy_pct"], nan=0.0)
    lc.close()

    window = max(1, int(round(args.hotspot_m / spacing)))
    rrows, hot = [], []
    for ti, ri, a, b in index:
        p, rs = trips[ti]
        name, coords, dist = rs[ri]
        m = route_metrics(vals[a:b], spacing)
        rrows.append({"pair": int(p["pair"]), "kind": p["kind"], "venue": p["venue"],
                      "route": name, "distance_m": round(dist),
                      "walk_min": round(dist / WALK_M_PER_MIN, 1),
                      "canopy_pct": round(float(canopy[a:b].mean()), 2), **m})
        i, w = hottest_window(vals[a:b], window)
        if i is not None:
            mid = a + i + window // 2
            hot.append({"pair": int(p["pair"]), "venue": p["venue"], "route": name,
                        "lon": round(float(pts[min(mid, b - 1), 0]), 5),
                        "lat": round(float(pts[min(mid, b - 1), 1]), 5),
                        "window_dlst_c": round(w, 3),
                        "window_canopy_pct": round(float(canopy[a + i:a + i + window].mean()), 2)})
    routes = pd.DataFrame(rrows)
    routes.to_csv(tables / "venue_route_exposure.csv", index=False)

    trows = []
    for (pair, venue, kind), g in routes.groupby(["pair", "venue", "kind"], sort=False):
        s = trip_summary(g, cap)
        if s:
            trows.append({"pair": pair, "venue": venue, "kind": kind, **s})
    tr = pd.DataFrame(trows)
    tr.to_csv(tables / "venue_trip_exposure.csv", index=False)
    log.info("%d trips scored on the observed surface", len(tr))

    # hotspots on the default approach (the shortest candidate), one per ~150 m cell so the
    # same stretch of road reached by several trips is listed once, with a trip count
    hs = pd.DataFrame(hot)
    if not hs.empty and not tr.empty:
        hs = hs.merge(tr[["pair", "shortest_route"]], on="pair")
        hs = hs[hs["route"] == hs["shortest_route"]].drop(columns="shortest_route")
        hs["cell"] = list(zip((hs["lon"] / 0.0015).round(), (hs["lat"] / 0.0015).round()))
        hs = (hs.sort_values("window_dlst_c", ascending=False)
                .groupby("cell", sort=False)
                .agg(venue=("venue", "first"), lon=("lon", "first"), lat=("lat", "first"),
                     window_dlst_c=("window_dlst_c", "first"),
                     window_canopy_pct=("window_canopy_pct", "first"),
                     trips=("pair", "nunique"),
                     venues=("venue", lambda s: "; ".join(sorted(set(s)))))
                .reset_index(drop=True)
                .sort_values("window_dlst_c", ascending=False)
                .head(args.top_hotspots))
    hs.to_csv(tables / "venue_hotspots.csv", index=False)

    # sampling, per venue
    samp = (pairs.groupby("venue")
                 .agg(trips_planned=("pair", "count"),
                      near_venue=("kind", lambda s: int((s == "near-venue").sum())),
                      sampled_origin=("kind", lambda s: int((s == "sampled-origin").sum())),
                      top_up=("kind", lambda s: int((s == "top-up").sum())),
                      median_straight_km=("straight_km", "median"),
                      median_origin_canopy=("mean_canopy_100m", "median"))
                 .reset_index())
    scored = tr.groupby("venue")["pair"].count().rename("trips_scored")
    samp = samp.merge(scored, on="venue", how="left").fillna({"trips_scored": 0})
    samp["low_sample"] = samp["trips_scored"] < LOW_SAMPLE_TRIPS
    samp.round(3).to_csv(tables / "venue_sampling.csv", index=False)

    # per-venue priority
    pri = (tr.groupby("venue")
             .agg(trips=("pair", "count"),
                  approach_dlst_c=("shortest_dlst_c", "mean"),
                  approach_dlst_sd=("shortest_dlst_c", "std"),
                  approach_hot_share=("shortest_hot_share", "mean"),
                  approach_excess_degmin=("shortest_excess_degmin", "mean"),
                  reachable_cooling_c=("reachable_cooling_c", "mean"),
                  uncapped_cooling_c=("uncapped_cooling_c", "mean"),
                  share_trips_0p5c=("reachable_cooling_c", lambda s: (s >= 0.5).mean()))
             .reset_index())
    heat_f = tables / "venue_heat.csv"
    if heat_f.exists():
        pri = pri.merge(pd.read_csv(heat_f)[["venue", "obs_dlst_c", "canopy_100m",
                                             "impervious_100m"]]
                        .rename(columns={"obs_dlst_c": "venue_disc_dlst_c"}),
                        on="venue", how="left")
    pri["low_sample"] = pri["trips"] < LOW_SAMPLE_TRIPS
    pri["priority_class"] = [classify(a, r, args.hot, args.routable)
                             for a, r in zip(pri["approach_dlst_c"], pri["reachable_cooling_c"])]
    pri = pri.sort_values("approach_dlst_c", ascending=False).round(3)
    pri.to_csv(tables / "venue_priority.csv", index=False)
    figure(pri, figs / "venue_priority.png", args.hot, args.routable)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        log.info("\n%s", pri.to_string(index=False))
        log.info("\nhottest approach stretches:\n%s", hs.head(10).to_string(index=False))
    log.info("\nTables -> %s", tables)


if __name__ == "__main__":
    main()
