"""One-off experiment: 10 named USC-area residences -> Grace Ford Salvatori Hall (GFS).

    python -m scripts.evaluate_fixed_pairs --provider ors

Unlike evaluate_routes.py, pairs here are not sampled -- they're a fixed list of
geocoded addresses supplied by the user. Reuses evaluate_routes.py's scoring
loop (cached_candidates / Recommender / decide) so the two experiments stay
scored identically.

Writes reports/tables/route_eval_gfs.csv.
"""
import argparse
import logging

import pandas as pd

from shadewalk import model
from shadewalk.config import load_config
from shadewalk.landcover import LandCover
from shadewalk.recommend import Recommender
from shadewalk.routing import FreeRouteClient, ORSClient, haversine
from shadewalk.scoring import decide, scoring_settings

from scripts.evaluate_routes import EVAL_HOURS, QuotaExceeded, _copy, cached_candidates

log = logging.getLogger(__name__)

# Destination, fixed for every pair.
DEST = ("GFS", -118.2880311, 34.0213070)

# Origins: (name, lon, lat), geocoded from the addresses the user supplied via
# Nominatim (nominatim.openstreetmap.org), not guessed.
ORIGINS = [
    ("The Lorenzo", -118.2726226, 34.0286812),
    ("University Gateway", -118.2793319, 34.0233065),
    ("Icon Plaza", -118.2816684, 34.0185693),
    ("West 27th Place", -118.2763462, 34.0270769),
    ("The Shrine Collection", -118.2798977, 34.0252346),
    ("Element by Stuho", -118.2843189, 34.0320848),
    ("Hub LA Coliseum", -118.2826530, 34.0152640),
    ("Hub LA Figueroa", -118.2767036, 34.0268782),
    ("Tuscany Apartments", -118.2826590, 34.0163910),
    ("The 505", -118.2775620, 34.0240084),
]


def make_pairs(lc):
    dname, dlon, dlat = DEST
    rows = []
    for i, (oname, olon, olat) in enumerate(ORIGINS):
        f = lc.features([olon], [olat])
        rows.append({
            "pair": i, "name": oname,
            "start_lon": olon, "start_lat": olat,
            "end_lon": dlon, "end_lat": dlat,
            "straight_km": round(haversine(olon, olat, dlon, dlat) / 1000.0, 3),
            "mean_canopy_100m": round(float(f.get("canopy_100m", f.get("canopy_pct"))[0]), 2),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sleep", type=float, default=1.6, help="seconds between ORS calls")
    ap.add_argument("--offline", action="store_true",
                    help="score only pairs already in the cache; make no API calls")
    ap.add_argument("--provider", choices=["ors", "freeroute"], default="ors")
    ap.add_argument("--filtered", action="store_true",
                    help="apply the legacy filters (config scoring_filtered) and write "
                         "tables with a _filtered suffix")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    tables = cfg.path("reports", "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)
    cache = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes" / args.provider / "fixed_gfs"
    cache.mkdir(parents=True, exist_ok=True)
    # an offline run never calls the API, so it must not demand a key
    key = "offline-no-calls" if args.offline else None
    router = (ORSClient(cfg, api_key=key) if args.provider == "ors"
              else FreeRouteClient(cfg, api_key=key))

    lc = LandCover.from_config(cfg)
    pairs = make_pairs(lc)
    log.info("Destination: GFS (%.6f, %.6f)", DEST[2], DEST[1])
    for _, p in pairs.iterrows():
        log.info("  %-24s canopy_100m=%5.1f  straight=%.2fkm", p["name"], p["mean_canopy_100m"], p["straight_km"])

    rec = Recommender(cfg, model.load(cfg), router, lc)
    sc = scoring_settings(cfg, args.filtered)
    sfx = "_filtered" if args.filtered else ""

    rows, ranked_rows, failed = [], [], 0
    for _, p in pairs.iterrows():
        try:
            routes = cached_candidates(router, p, cache, args.sleep, args.offline)
        except QuotaExceeded as e:
            log.warning("ORS quota exhausted at pair %s: %s", p["name"], e)
            break
        if not routes or len(routes) < 2:
            failed += 1
            log.warning("  %s: unroutable or only one candidate, skipped", p["name"])
            continue
        for hour in EVAL_HOURS:
            stats = [rec._stats(r, hour, use_model=True) for r in routes]
            base = decide([s for s in map(_copy, stats)], sc["weights"], sc["max_detour"], sc["min_cooling_c"])
            short, best = base.shortest, base.chosen
            rows.append({
                "pair": int(p["pair"]), "name": p["name"],
                "mean_canopy_100m": p["mean_canopy_100m"], "straight_km": p["straight_km"],
                "hour": hour, "n_candidates": len(routes),
                "shortest_m": round(short.distance_m), "chosen_m": round(best.distance_m),
                "detour_pct": round(100 * (best.distance_m / short.distance_m - 1), 2),
                "mean_drop_c": round(short.mean_lst_c - best.mean_lst_c, 3),
                "peak_drop_c": round(short.peak_lst_c - best.peak_lst_c, 3),
                "shade_gain_pct": round(best.shade_pct - short.shade_pct, 3),
                "changed": best.name != short.name,
            })
            for rank, s in enumerate(base.ranked, 1):
                status = ("chosen" if s is best else "shortest" if s is short
                          else "ok" if s.eligible else "too long")
                ranked_rows.append({
                    "pair": int(p["pair"]), "name": p["name"], "hour": hour, "rank": rank,
                    "route_name": s.name, "distance_m": round(s.distance_m),
                    "mean_lst_c": round(s.mean_lst_c, 3), "score": s.score, "status": status,
                })
    lc.close()

    ev = pd.DataFrame(rows)
    out = tables / f"route_eval_gfs{sfx}.csv"
    ev.to_csv(out, index=False)
    ranked_out = tables / f"route_eval_gfs_ranked{sfx}.csv"
    pd.DataFrame(ranked_rows).to_csv(ranked_out, index=False)
    if ev.empty:
        log.warning("No pair-hours scored (quota blocked on the first pair, or all unroutable).")
        return
    log.info("%d unroutable / skipped", failed)
    print(f"\n--- per residence (mean over hours {EVAL_HOURS}) ---")
    print(ev.groupby("name")[["mean_canopy_100m", "straight_km", "detour_pct",
                              "mean_drop_c", "changed"]].mean().round(3).to_string())
    print(f"\nWrote {len(ev)} pair-hours -> {out}")
    print(f"Wrote {len(ranked_rows)} ranked candidate rows -> {ranked_out}")


if __name__ == "__main__":
    main()
