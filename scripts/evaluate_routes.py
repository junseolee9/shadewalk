"""Task 5: does the recommender actually produce cooler walks than the shortest path?

    python -m scripts.evaluate_routes --pairs 100

Builds a fixed set of origin/destination pairs, fetches the ORS candidates once and
caches them on disk, then re-scores those cached candidates under every weighting and
detour cap. Only the first run spends API calls; the sensitivity sweep is free.

Writes reports/tables/route_eval.csv, route_sensitivity.csv and
reports/figures/tradeoff.png.
"""
import argparse
import json
import logging
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from shadewalk import model  # noqa: E402
from shadewalk.config import load_config  # noqa: E402
from shadewalk.landcover import LandCover  # noqa: E402
from shadewalk.recommend import Recommender, summer_dates  # noqa: E402
from shadewalk.routing import FreeRouteClient, ORSClient, Route, haversine  # noqa: E402
from shadewalk.scoring import decide_with, scoring_settings  # noqa: E402

log = logging.getLogger(__name__)
EVAL_HOURS = (10, 13, 16)


# Canopy strata for the stratified sample. Uniform sampling over built-up land draws
# mostly from the uniformly paved interior of the basin, where no candidate route differs
# much from any other -- which averages the interesting cases away.
STRATA = (("low", 0.0, 6.0), ("mid", 6.0, 18.0), ("high", 18.0, 101.0))

# A pair class is (label, pool for the first endpoint, pool for the second). The default
# samples both endpoints from one stratum, so a trip stays inside a uniformly leafy or
# uniformly paved neighbourhood. "cross" instead spans the canopy gradient: over the
# within-stratum pairs, endpoint canopy *contrast* predicted the available cooling better
# (r = 0.43) than the canopy *level* we stratified on (r = 0.27), but the cooling it
# unlocked sat mostly outside the detour cap -- which is what the cross class measures
# directly rather than by extrapolation.
PAIR_CLASSES = {
    "stratified": [(s, s, s) for s, _, _ in STRATA],
    "uniform": [("all", "all", "all")],
    "cross": [("cross", "low", "high")],
}


def _point_pool(lc, b, rng, want, bucketed):
    """Draw random built-up points until each pool in `want` has that many candidates.

    With `bucketed`, a point lands in the pool for its own canopy stratum; otherwise every
    point lands in the single "all" pool.
    """
    pool = {k: [] for k in want}
    tries = 0
    while any(len(pool[k]) < want[k] for k in want) and tries < 2000:
        tries += 1
        lon = rng.uniform(b.min_lon, b.max_lon, 4096)
        lat = rng.uniform(b.min_lat, b.max_lat, 4096)
        f = lc.features(lon, lat)
        imp, can = f["impervious_pct"], f.get("canopy_100m", f["canopy_pct"])
        ok = np.nonzero(np.isfinite(imp) & (imp > 10) & np.isfinite(can))[0]
        for i in ok:
            name = ("all" if not bucketed else
                    next((s for s, lo2, hi2 in STRATA if lo2 <= can[i] < hi2), None))
            if name in pool and len(pool[name]) < want[name]:
                pool[name].append((float(lon[i]), float(lat[i]), float(can[i])))
    return pool


def _pair_row(pair_id, label, p1, p2, d):
    """One pair-list row. Both endpoint canopies are kept, not just their mean: for a
    cross pair the mean is actively misleading (low 1.6 + high 24.6 reads as "mid")."""
    (x1, y1, c1), (x2, y2, c2) = p1, p2
    return {"pair": pair_id, "stratum": label,
            "start_lon": x1, "start_lat": y1, "end_lon": x2, "end_lat": y2,
            "straight_km": round(d, 3), "mean_canopy_100m": round((c1 + c2) / 2, 2),
            "start_canopy_100m": round(c1, 2), "end_canopy_100m": round(c2, 2),
            "canopy_contrast_pp": round(abs(c1 - c2), 2)}


def fill_strata_live(cfg, router, cache, target_n, seed, min_km, max_km, sleep_s,
                     mode="stratified"):
    """Fetch pairs class by class, never moving on until `target_n` of them have a
    live, cached route. A pair that turns out unroutable (bad coordinates, no footpath
    in that spot) is simply discarded and replaced with a fresh random draw from the
    same class -- so every run ends with exactly `target_n` per class rather than
    "however many happened to survive".
    """
    rng = np.random.default_rng(seed)
    b = cfg.bbox
    lc = LandCover.from_config(cfg)
    classes = PAIR_CLASSES[mode]
    want = {p: 40 * target_n for _, a, bn in classes for p in (a, bn)}
    pool = _point_pool(lc, b, rng, want, bucketed=mode != "uniform")
    lc.close()

    rows, pair_id = [], 0
    for name, pool_a, pool_b in classes:
        pts_a, pts_b = pool[pool_a], pool[pool_b]
        same = pool_a == pool_b
        log.info("class %-6s: pools of %d/%d candidate points, filling to %d routable pairs",
                 name, len(pts_a), len(pts_b), target_n)
        success, attempts, tried = 0, 0, set()
        max_attempts = max(2000, 300 * target_n)
        while success < target_n and attempts < max_attempts:
            attempts += 1
            if len(pts_a) < 2 or len(pts_b) < 2:
                break
            i, j = rng.integers(0, len(pts_a)), rng.integers(0, len(pts_b))
            if same and i == j:
                continue
            if (i, j) in tried or (same and (j, i) in tried):
                continue
            tried.add((i, j))
            p1, p2 = pts_a[i], pts_b[j]
            # Direction is immaterial on an undirected pedestrian graph, so a cross class
            # randomises which endpoint is the origin rather than spending calls on both.
            if not same and rng.random() < 0.5:
                p1, p2 = p2, p1
            d = float(haversine(p1[0], p1[1], p2[0], p2[1])) / 1000.0
            if not (min_km <= d <= max_km):
                continue
            # The cache key must be unique per *attempt*, not per success: reusing a
            # not-yet-incremented pair_id here means a failed attempt's cached error
            # would wrongly short-circuit the next, entirely different, coordinate pair
            # that happens to land in the same unincremented slot (confirmed: this was
            # silently capping the real hit rate to a few percent).
            row = pd.Series(_pair_row(pair_id, name, p1, p2, d))
            pair_id += 1
            try:
                routes = cached_candidates(router, row, cache, sleep_s)
            except QuotaExceeded as e:
                # Preserve whatever was already filled rather than losing it to an
                # unwound exception; the caller just gets a short result and logs it.
                log.warning("\nQuota exhausted mid-fill (class %s, %d/%d so far): %s",
                           name, success, target_n, e)
                return pd.DataFrame(rows), True
            if not routes or len(routes) < 2:
                continue  # unroutable -- discard and let the loop draw a fresh random pair
            rows.append(row.to_dict())
            success += 1
        if success < target_n:
            log.warning("  class %s: only %d/%d routable pairs found in %d attempts",
                       name, success, target_n, attempts)
        else:
            log.info("  class %s: filled (%d attempts, %.0f%% hit rate)",
                     name, attempts, 100 * success / attempts)
    return pd.DataFrame(rows), False


def pairs_path(cfg, provider, mode):
    """Where a pair list lives. The provider is part of the name because the two routers
    disagree about which coordinates are routable, and the mode because a stratified and a
    cross pair list are different experiments that must not overwrite each other."""
    return cfg.path("data", "dataset_csv").parent / f"route_pairs_{provider}_{mode}.csv"


def make_pairs(cfg, n, seed, provider, min_km=0.8, max_km=3.0, mode="stratified"):
    """Origin/destination pairs inside the LA box, saved once and reused.

    Points are rejected unless they sit on built-up land (impervious > 10 %), which keeps
    them off the ocean and out of the mountains where no pedestrian network exists. Pairs
    are then allocated evenly across the classes in `PAIR_CLASSES[mode]`, so that leafy
    areas -- where a cooler alternative can plausibly exist -- are represented rather than
    drowned out by the basin's paved interior.

    Unlike `fill_strata_live` this makes no API call, so it cannot guarantee that a pair is
    routable; it exists for `--offline` re-scoring of pairs already in the cache.
    """
    path = pairs_path(cfg, provider, mode)
    if path.exists():
        return pd.read_csv(path)

    rng = np.random.default_rng(seed)
    b = cfg.bbox
    lc = LandCover.from_config(cfg)
    classes = PAIR_CLASSES[mode]
    quota = max(1, n // len(classes))

    # Collect a pool per stratum first, then pair *within* a class. Drawing random points
    # and hoping both land in the same stratum finds almost no high-canopy pairs, because
    # high-canopy built-up land is rare; drawing each endpoint from its own named pool
    # avoids that scarcity for the cross class too.
    want = {p: 8 * quota for _, a, bn in classes for p in (a, bn)}
    rows = []
    try:
        pool = _point_pool(lc, b, rng, want, bucketed=mode != "uniform")
        for name, pool_a, pool_b in classes:
            pts_a, pts_b = pool[pool_a], pool[pool_b]
            same = pool_a == pool_b
            log.info("  class %-6s pools=%d/%d, need %d pairs",
                     name, len(pts_a), len(pts_b), quota)
            made, attempts = 0, 0
            while made < quota and attempts < 60000 and len(pts_a) > 1 and len(pts_b) > 1:
                attempts += 1
                i, j = rng.integers(0, len(pts_a)), rng.integers(0, len(pts_b))
                if same and i == j:
                    continue
                p1, p2 = pts_a[i], pts_b[j]
                if not same and rng.random() < 0.5:
                    p1, p2 = p2, p1
                d = float(haversine(p1[0], p1[1], p2[0], p2[1])) / 1000.0
                if not (min_km <= d <= max_km):
                    continue
                rows.append(_pair_row(len(rows), name, p1, p2, d))
                made += 1
            if made < quota:
                log.warning("  class %s: only %d/%d pairs found", name, made, quota)
    finally:
        lc.close()
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    log.info("Wrote %d pairs -> %s", len(out), path)
    if len(out):
        log.info("  classes: %s", out["stratum"].value_counts().to_dict())
    return out


class QuotaExceeded(RuntimeError):
    """The ORS daily/rate quota is gone; stop rather than burn through the pair list."""


# 403/429 are explicit quota/rate-limit signals; caching them as "unroutable" would
# permanently poison the cache, so they abort the run instead. A bare 500 is NOT included:
# confirmed empirically (pair failed, two unrelated pairs immediately after succeeded) that
# freeroute.org returns a generic 500 for specific unroutable coordinates (observed near
# LAX, where the foot-walking graph has no connectivity) rather than a clean 400 -- that is
# a per-pair failure, not quota, and belongs in the normal "unroutable" cache path below.
TRANSIENT = ("403", "429", "502", "503", "504", "Quota exceeded", "rate limit")


def cached_candidates(router, pair, cache_dir, sleep_s, offline=False):
    """ORS candidates for one pair, cached as JSON so a re-run costs no API calls."""
    f = cache_dir / f"pair_{int(pair['pair']):04d}.json"
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("error"):
            return None
        cap = router.cfg.get("max_candidates")
        routes = d["routes"][:cap] if cap else d["routes"]
        return [Route(r["name"], [tuple(c) for c in r["coords"]], r["distance_m"], r["source"])
                for r in routes]
    if offline:
        return None
    try:
        routes = router.candidates((pair["start_lon"], pair["start_lat"]),
                                   (pair["end_lon"], pair["end_lat"]))
    except Exception as e:
        msg = str(e)
        if any(t in msg for t in TRANSIENT):
            raise QuotaExceeded(msg[:200])
        f.write_text(json.dumps({"error": msg[:200]}))   # genuinely unroutable: remember it
        log.warning("  pair %s unroutable: %s", pair["pair"], msg[:90])
        return None
    finally:
        time.sleep(sleep_s)                      # stay inside the free ORS quota
    f.write_text(json.dumps({"routes": [{"name": r.name, "coords": r.coords,
                                         "distance_m": r.distance_m, "source": r.source}
                                        for r in routes]}))
    return routes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--sleep", type=float, default=1.6, help="seconds between ORS calls")
    ap.add_argument("--offline", action="store_true",
                    help="score only pairs already in the cache; make no API calls")
    ap.add_argument("--uniform", action="store_true",
                    help="uniform sampling over built-up land instead of canopy-stratified")
    ap.add_argument("--cross", action="store_true",
                    help="pair a low-canopy endpoint with a high-canopy one, so the trip "
                         "crosses the canopy gradient instead of staying inside one stratum")
    ap.add_argument("--provider", choices=["ors", "freeroute"], default="ors",
                    help="directions provider -- each has its own daily quota and its own "
                         "route cache, so switching providers never reuses the wrong routes")
    ap.add_argument("--filtered", action="store_true",
                    help="apply the legacy filters (config scoring_filtered: 1.3x detour cap, "
                         "1 degC minimum cooling) and write tables with a _filtered suffix")
    ap.add_argument("--per-trip", action="store_true",
                    help="score with the earlier per-trip min-max normalisation instead of the "
                         "fixed scales, writing tables with a _pertrip suffix")
    ap.add_argument("--model", choices=["base", "v2"], default="base",
                    help="v2 = the 20-feature model (buildings, weather, terrain), scored on a "
                         "typical summer day; writes tables with a _v2 suffix")
    args = ap.parse_args()
    if args.uniform and args.cross:
        ap.error("--uniform and --cross are different sampling designs; pick one")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    seed = cfg["preprocess"]["random_seed"]
    tables = cfg.path("reports", "tables_dir")
    figures = cfg.path("reports", "figures_dir")
    cache = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes"
    for d in (tables, figures, cache):
        d.mkdir(parents=True, exist_ok=True)

    mode = "uniform" if args.uniform else "cross" if args.cross else "stratified"
    # The cache key is the pair index alone, so each sampling design needs its own
    # directory: dropping cross pairs into .../stratified would replay the cached routes
    # of entirely different coordinates under the same pair_%04d names.
    cache = cache / args.provider / mode
    cache.mkdir(parents=True, exist_ok=True)
    suffix = (("" if mode == "stratified" else f"_{mode}") + ("_filtered" if args.filtered else "")
              + ("_pertrip" if args.per_trip and not args.filtered else "")
              + ("_v2" if args.model == "v2" else ""))
    # an offline run never calls the API, so it must not demand a key
    key = "offline-no-calls" if args.offline else None
    router = (ORSClient(cfg, api_key=key) if args.provider == "ors"
              else FreeRouteClient(cfg, api_key=key))
    log.info("Provider: %s | mode: %s | cache: %s", args.provider, mode, cache)

    if args.offline:
        pairs = make_pairs(cfg, args.pairs, seed, args.provider, mode=mode)
    else:
        # Guaranteed fill: never move to the next stratum, and never report a run short
        # of its target, because a few pairs landed somewhere unroutable. Each stratum
        # gets exactly `target_n` *routable* pairs, retrying fresh random draws until it
        # does. This replaces the old "draw N pairs once, keep whichever survive" design,
        # which could under-represent a stratum purely because of bad luck.
        target_n = max(1, args.pairs // len(PAIR_CLASSES[mode]))
        pairs, fill_quota_hit = fill_strata_live(
            cfg, router, cache, target_n, seed,
            min_km=0.8, max_km=3.0, sleep_s=args.sleep, mode=mode)
        pp = pairs_path(cfg, args.provider, mode)
        pairs.to_csv(pp, index=False)
        log.info("Wrote %d guaranteed-routable pairs -> %s", len(pairs), pp)
        if fill_quota_hit and pairs.empty:
            log.warning("Quota hit before any pair was filled; nothing to score. "
                       "Re-run the same command once the quota resets.")
            return
    lc = LandCover.from_config(cfg)
    dates = None
    if args.model == "v2":
        cfg["model"]["path"] = cfg["model"]["v2_path"]
        dates = summer_dates(cfg, cfg["model"].get("v2_eval_date_step", 7))
        log.info("Model v2: %s, each trip averaged over %d summer days (%s ... %s)",
                 cfg["model"]["path"], len(dates), dates[0], dates[-1])
    rec = Recommender(cfg, model.load(cfg), router, lc, dates=dates)
    sc = scoring_settings(cfg, args.filtered)
    if args.per_trip:
        sc["normalization"] = "per_trip"
    log.info("filters: max_detour=%s, min_cooling_c=%s | normalization=%s",
             sc["max_detour"], sc["min_cooling_c"], sc.get("normalization", "per_trip"))

    log.info("Scoring %d pairs at hours %s%s", len(pairs), EVAL_HOURS,
             " (offline: cached pairs only)" if args.offline else "")
    rows, sens, ranked, failed, quota_hit = [], [], [], 0, None
    for _, p in pairs.iterrows():
        try:
            routes = cached_candidates(router, p, cache, args.sleep, args.offline)
        except QuotaExceeded as e:
            # keep whatever has been scored; the cache makes a later resume cheap
            quota_hit = int(p["pair"])
            log.warning("\nORS quota exhausted at pair %d: %s", quota_hit, e)
            log.warning("Re-run the same command later; cached pairs are not re-fetched.")
            break
        if not routes or len(routes) < 2:
            failed += 1
            continue
        for hour in EVAL_HOURS:
            stats = [rec._stats(r, hour, use_model=True) for r in routes]

            base = decide_with([s for s in map(_copy, stats)], sc)
            short, best = base.shortest, base.chosen
            # Cooling still reachable *after* the detour cap: `base.ranked` carries the
            # eligibility decide() just made, so this is the pre-cap column's in-cap twin.
            eligible = [s for s in base.ranked if s.eligible]
            rows.append({
                "pair": int(p["pair"]), "stratum": p.get("stratum", "all"),
                "mean_canopy_100m": p.get("mean_canopy_100m", float("nan")),
                "start_canopy_100m": p.get("start_canopy_100m", float("nan")),
                "end_canopy_100m": p.get("end_canopy_100m", float("nan")),
                "canopy_contrast_pp": p.get("canopy_contrast_pp", float("nan")),
                "hour": hour, "n_candidates": len(routes),
                "n_eligible": len(eligible),
                "shortest_m": round(short.distance_m), "chosen_m": round(best.distance_m),
                "detour_pct": round(100 * (best.distance_m / short.distance_m - 1), 2),
                "mean_drop_c": round(short.mean_lst_c - best.mean_lst_c, 3),
                "peak_drop_c": round(short.peak_lst_c - best.peak_lst_c, 3),
                "shade_gain_pct": round(best.shade_pct - short.shade_pct, 3),
                "changed": best.name != short.name,
                # What the coolest candidate offered, over the *whole* pool: `stats` was
                # never passed through decide() (that ran on copies), so .eligible is still
                # the default True here and the detour cap is NOT applied. Deliberate --
                # this column is the upper bound before cap and min-cooling rule, and the
                # paper reports it as such; do not "fix" it into an eligible-only maximum
                # without re-running the evaluation and updating Table 4.
                "best_available_drop_c": round(
                    short.mean_lst_c - min(s.mean_lst_c for s in stats if s.eligible), 3),
                "best_eligible_drop_c": round(
                    short.mean_lst_c - min(s.mean_lst_c for s in eligible), 3),
            })

            # One row per candidate, so a rejected-but-cooler route is visible rather than
            # collapsed into a single margin. `base.ranked` is score order, ineligible last.
            for rank, s in enumerate(base.ranked, 1):
                ranked.append({
                    "pair": int(p["pair"]), "stratum": p.get("stratum", "all"), "hour": hour,
                    "rank": rank, "route": s.name, "distance_m": round(s.distance_m),
                    "detour_pct": round(100 * (s.distance_m / short.distance_m - 1), 2),
                    "mean_lst_c": round(s.mean_lst_c, 3),
                    "drop_vs_shortest_c": round(short.mean_lst_c - s.mean_lst_c, 3),
                    "shade_pct": round(s.shade_pct, 2),
                    "score": None if s.score is None else round(s.score, 4),
                    "status": ("shortest" if s.name == short.name else
                               "chosen" if s.name == best.name else
                               "too long" if not s.eligible else "ok"),
                })

            for detour in DETOUR_CAPS:
                for wname, w in WEIGHT_SETS.items():
                    for min_cool in MIN_COOLING:
                        d2 = decide_with([s for s in map(_copy, stats)], sc, w, detour, min_cool)
                        sens.append({"pair": int(p["pair"]), "hour": hour,
                                     "max_detour": _label(detour),
                                     "weights": wname, "min_cooling_c": _label(min_cool),
                                     "mean_drop_c": d2.shortest.mean_lst_c - d2.chosen.mean_lst_c,
                                     "detour_pct": 100 * (d2.chosen.distance_m / d2.shortest.distance_m - 1),
                                     "changed": d2.chosen.name != d2.shortest.name})
        if len(rows) % 60 == 0:
            log.info("  %d pair-hours scored", len(rows))
    lc.close()

    # Each sampling design keeps its own tables, so a cross run never overwrites the
    # stratified evaluation the report is built on.
    ev = pd.DataFrame(rows)
    ev.to_csv(tables / f"route_eval{suffix}.csv", index=False)
    if ev.empty:
        log.warning("No pair-hours scored this run (quota likely blocked on the very first "
                   "pair). Nothing to summarise; re-run once the quota resets.")
        return
    pd.DataFrame(ranked).to_csv(tables / f"route_ranked{suffix}.csv", index=False)
    sn = pd.DataFrame(sens)
    agg = dict(mean_cooling_c=("mean_drop_c", "mean"),
               mean_detour_pct=("detour_pct", "mean"),
               changed_share=("changed", "mean"))
    # headline sweep: weights x detour cap, at the configured cooling threshold
    summary = (sn[sn["min_cooling_c"] == _label(sc["min_cooling_c"])]
               .groupby(["weights", "max_detour"]).agg(**agg).round(3).reset_index())
    summary.to_csv(tables / f"route_sensitivity{suffix}.csv", index=False)
    # how much the minimum-cooling rule itself suppresses, at the default weights
    thr = (sn[sn["weights"] == DEFAULT_WEIGHTS]
           .groupby(["min_cooling_c", "max_detour"]).agg(**agg).round(3).reset_index())
    thr.to_csv(tables / f"route_threshold{suffix}.csv", index=False)

    log.info("\n%d pairs unroutable / skipped", failed)
    if quota_hit is not None:
        log.info("stopped early at pair %d (ORS quota); %d pairs scored so far",
                 quota_hit, ev["pair"].nunique())
    log.info("pair-hours scored: %d  (routes changed in %.0f%%)", len(ev), 100 * ev["changed"].mean())
    print("\n--- by hour ---")
    print(ev.groupby("hour")[["mean_drop_c", "peak_drop_c", "shade_gain_pct",
                              "detour_pct", "changed"]].mean().round(3).to_string())
    strat = (ev.groupby("stratum")
               .agg(n=("pair", "count"), canopy=("mean_canopy_100m", "mean"),
                    contrast=("canopy_contrast_pp", "mean"),
                    available=("best_available_drop_c", "mean"),
                    eligible_available=("best_eligible_drop_c", "mean"),
                    mean_drop_c=("mean_drop_c", "mean"),
                    detour_pct=("detour_pct", "mean"), changed=("changed", "mean"))
               .round(3).reset_index())
    strat.to_csv(tables / f"route_by_stratum{suffix}.csv", index=False)
    print("\n--- by canopy stratum ---")
    print(strat.to_string(index=False))
    print("\n--- sensitivity (weights x detour cap) ---")
    print(summary.to_string(index=False))
    print("\n--- effect of the minimum-cooling rule (default weights) ---")
    print(thr.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for wname, g in summary.groupby("weights"):
        g = g.sort_values("mean_detour_pct")
        ax.plot(g["mean_detour_pct"], g["mean_cooling_c"], "o-", label=wname, linewidth=2, markersize=6)
        for _, r in g.iterrows():
            ax.annotate(f"cap {r['max_detour']}", (r["mean_detour_pct"], r["mean_cooling_c"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("mean detour over shortest route (%)")
    ax.set_ylabel("mean cooling vs shortest route (°C)")
    ax.set_title("Cooling bought per unit of detour"
                 + (f" (min cooling {_label(sc['min_cooling_c'])} °C)" if args.filtered else ""))
    ax.grid(alpha=0.3)
    ax.legend(title="weights", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / f"tradeoff{suffix}.png", dpi=160)
    print(f"\nTables -> {tables}\nFigure -> {figures / f'tradeoff{suffix}.png'}")


# Filter settings swept for the sensitivity tables; None = filter off (the default run).
MIN_COOLING = (None, 0.0, 0.25, 0.5, 1.0)   # the "only detour if it buys something" threshold
DETOUR_CAPS = (None, 1.1, 1.2, 1.3, 1.5)


def _label(v):
    """Filter value as a table label: "none" when the filter is off."""
    return "none" if v is None else f"{v:g}"
DEFAULT_WEIGHTS = "heat-led (0.4/0.3/0.3)"
WEIGHT_SETS = {
    DEFAULT_WEIGHTS: {"heat": 0.4, "no_shade": 0.3, "distance": 0.3},
    "heat-only (1/0/0)": {"heat": 1.0, "no_shade": 0.0, "distance": 0.0},
    "shade-led (0.2/0.6/0.2)": {"heat": 0.2, "no_shade": 0.6, "distance": 0.2},
    "distance-led (0.2/0.2/0.6)": {"heat": 0.2, "no_shade": 0.2, "distance": 0.6},
}


def _copy(s):
    """decide() mutates eligible/score, so each setting is scored on a fresh copy."""
    from dataclasses import replace
    return replace(s)


if __name__ == "__main__":
    main()
