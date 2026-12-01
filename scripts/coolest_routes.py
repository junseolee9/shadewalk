"""The coolest possible route, scored on observed LST rather than the model.

    python -m scripts.coolest_routes --stage graphs   # download OSM walk networks (network, no API key)
    python -m scripts.coolest_routes --stage score    # needs the ECOSTRESS granules on disk
    python -m scripts.coolest_routes                  # both

Two review points are answered here at once.

1. "Show the extreme spread / the coolest possible route." The ORS candidates are a sample
   of the corridor. Here every cached trip is re-solved on the OSM pedestrian graph with a
   heat-penalised shortest path (shadewalk.graph_routing), sweeping the penalty from zero
   (the shortest path) to very large (the coolest path the network allows). That gives the
   length-versus-heat front for each trip, and its two ends are the spread.

2. "Use the true temperature, and use the spread to normalise the weights." Edge heat is
   the observed ECOSTRESS within-scene anomaly (scene mean subtracted, the model's target),
   averaged over every June--July scene that observed the edge. With the spread measured
   across all trips, heat and detour are normalised by *fixed* scales instead of the
   per-trip min--max used by scoring.decide, so a weight becomes an explicit exchange rate
   (percent detour accepted per degree of cooling).

Writes, under reports/tables:
  coolest_routes.csv          one row per trip: shortest / ORS-best / graph-coolest at each cap
  coolest_routes_front.csv    every distinct path the sweep found, per trip
  coolest_routes_ors.csv      every cached ORS candidate on the same observed surface
  coolest_routes_summary.csv  spreads and how much the ORS sample misses
  coolest_routes_weights.csv  fixed-scale weights -> exchange rate, rerouting, cooling, detour
                              (no detour cap and no minimum-cooling rule; a 1.3x-capped
                              copy is included only for comparison)
and reports/figures/coolest_routes.png.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from shadewalk.config import load_config
from shadewalk.graph_routing import WalkGraph, coolest_paths, fetch_osm, trip_bbox
from shadewalk.routing import densify, haversine

log = logging.getLogger(__name__)

MODES = ("stratified", "cross")
CAPS = (1.1, 1.3, 1.5, 2.0, None)           # None = unconstrained
EDGE_SPACING_M = 30.0
MIN_SCENES = 2                              # an edge point needs this many observing scenes
MIN_VALID_SHARE = 0.6                       # an ORS candidate needs this share of observed points
MAX_SNAP_M = 150.0                          # endpoint farther than this from the graph: skip trip


# ------------------------------------------------------------------ trips

def load_trips(cfg, provider: str) -> list[dict]:
    """Every cached trip: endpoints from the first cached route, plus the ORS candidates."""
    root = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes" / provider
    processed = cfg.path("data", "dataset_csv").parent
    trips = []
    for mode in MODES:
        strata = {}
        plist = processed / f"route_pairs_{provider}_{mode}.csv"
        if plist.exists():
            p = pd.read_csv(plist)
            if "stratum" in p:
                strata = dict(zip(p["pair"].astype(int), p["stratum"]))
        for f in sorted((root / mode).glob("pair_*.json")):
            d = json.loads(f.read_text())
            if d.get("error") or not d.get("routes"):
                continue
            pair = int(f.stem.split("_")[1])
            r0 = d["routes"][0]["coords"]
            trips.append({"mode": mode, "pair": pair, "stratum": strata.get(pair, "n/a"),
                          "start": tuple(r0[0]), "end": tuple(r0[-1]),
                          "ors": [(r["coords"], float(r["distance_m"])) for r in d["routes"]]})
    return trips


def osm_cache(cfg) -> Path:
    return cfg.path("data", "dataset_csv").parent.parent / "cache" / "osm"


def stage_graphs(cfg, trips):
    failed = 0
    for i, t in enumerate(trips, 1):
        try:
            fetch_osm(trip_bbox(t["start"], t["end"]), osm_cache(cfg))
        except Exception as e:                         # keep going; a re-run retries it
            failed += 1
            log.warning("  %s pair %d: %s", t["mode"], t["pair"], str(e)[:120])
        if i % 10 == 0 or i == len(trips):
            log.info("  OSM networks: %d/%d (%d failed)", i, len(trips), failed)
    if failed:
        raise SystemExit(f"{failed} OSM downloads failed; re-run --stage graphs to retry them")


# ------------------------------------------------------------------ observed LST

class SceneAnomaly:
    """One granule's observed LST as a within-scene anomaly, with the training masks."""

    def __init__(self, g, cfg):
        import rasterio
        from pyproj import Transformer

        from shadewalk.ecostress import to_celsius

        pre = cfg["preprocess"]
        with rasterio.open(g.layers["LST"]) as src:
            lst = to_celsius(src.read(1), src)
            self.transform, crs = src.transform, src.crs
        lo, hi = pre["lst_valid_range_c"]
        valid = np.isfinite(lst) & (lst >= lo) & (lst <= hi)
        tests = {"cloud": lambda a: a == 0, "water": lambda a: a == 0,
                 "QC": lambda a: np.isin(a.astype("uint16") & 0b11, pre["keep_qc_values"]),
                 "LST_err": lambda a: np.isfinite(a) & (a <= pre["max_lst_err_k"])}
        for layer, test in tests.items():
            p = g.layers.get(layer)
            if p is None:
                continue
            with rasterio.open(p) as src:
                a = src.read(1).astype("float64")
            if a.shape == lst.shape:
                with np.errstate(invalid="ignore"):
                    valid &= test(a)
        # restrict to the study box, then the same robust cut and scene mean as the
        # training table (dataset.py), so "anomaly" means exactly what the model predicts
        rr, cc = np.indices(lst.shape)
        xs, ys = rasterio.transform.xy(self.transform, rr.ravel(), cc.ravel(), offset="center")
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
            np.asarray(xs), np.asarray(ys))
        valid &= np.asarray(cfg.bbox.contains(lon, lat)).reshape(lst.shape)
        vals = lst[valid]
        if vals.size:
            med = np.median(vals)
            mad = np.median(np.abs(vals - med))
            if mad > 0:
                valid &= np.abs(lst - med) <= pre["robust_z"] * 1.4826 * mad
        self.n_valid = int(valid.sum())
        self.mean = float(lst[valid].mean()) if self.n_valid else np.nan
        self.anom = np.where(valid, lst - self.mean, np.nan).astype("float32")
        self.to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    def sample(self, lon, lat):
        import rasterio
        xs, ys = self.to_crs.transform(np.asarray(lon), np.asarray(lat))
        rows, cols = rasterio.transform.rowcol(self.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)
        out = np.full(rows.shape, np.nan)
        ok = (rows >= 0) & (rows < self.anom.shape[0]) & (cols >= 0) & (cols < self.anom.shape[1])
        out[ok] = self.anom[rows[ok], cols[ok]]
        return out


def composite(cfg, lon, lat, months):
    """Mean observed anomaly at each point over every scene in `months`, and scene counts."""
    from shadewalk.ecostress import find_granules

    tz = cfg["timezone"]
    d0, d1 = cfg["daytime"]["start_hour"], cfg["daytime"]["end_hour"]
    granules = [g for g in find_granules(cfg.path("data", "ecostress_dir"))
                if g.local_time(tz).month in months and d0 <= g.local_time(tz).hour < d1]
    log.info("%d daytime granules in months %s", len(granules), months)
    s, c = np.zeros(lon.shape), np.zeros(lon.shape)
    used = []
    for i, g in enumerate(granules, 1):
        try:
            sc = SceneAnomaly(g, cfg)
        except Exception as e:                       # corrupt or partial download
            log.warning("  %s unreadable: %s", g.key, e)
            continue
        if sc.n_valid < cfg["preprocess"]["min_valid_pixels"]:
            continue
        v = sc.sample(lon, lat)
        ok = np.isfinite(v)
        if ok.mean() == 0:
            continue
        s[ok] += v[ok]
        c[ok] += 1
        used.append({"granule": g.key, "date": g.local_time(tz).date().isoformat(),
                     "hour": round(g.local_time(tz).hour + g.local_time(tz).minute / 60, 2),
                     "scene_mean_c": round(sc.mean, 2), "points_observed": int(ok.sum())})
        if i % 10 == 0:
            log.info("  %d/%d granules", i, len(granules))
    out = np.where(c >= MIN_SCENES, s / np.maximum(c, 1), np.nan)
    return out, c, pd.DataFrame(used)


# ------------------------------------------------------------------ scoring

def _route_heat(values):
    ok = np.isfinite(values)
    return float(np.nanmean(values)) if ok.mean() >= MIN_VALID_SHARE else np.nan


def stage_score(cfg, trips, months, out_dir: Path):
    spacing = cfg["routing"]["sample_spacing_m"]

    # 1. build every graph and collect all points to sample, so each granule is read once
    graphs, chunks, offset = [], [], 0
    for t in trips:
        osm = fetch_osm(trip_bbox(t["start"], t["end"]), osm_cache(cfg))
        g = WalkGraph.from_overpass(osm)
        if len(g.u) == 0:
            graphs.append(None)
            continue
        elon, elat, eidx = g.edge_sample_points(EDGE_SPACING_M)
        ors_pts = [densify([tuple(c) for c in coords], spacing) for coords, _ in t["ors"]]
        lon = np.concatenate([elon] + [p[:, 0] for p in ors_pts])
        lat = np.concatenate([elat] + [p[:, 1] for p in ors_pts])
        graphs.append({"g": g, "eidx": eidx, "n_edge_pts": len(elon),
                       "ors_sizes": [len(p) for p in ors_pts], "slice": (offset, offset + len(lon))})
        chunks.append((lon, lat))
        offset += len(lon)
    lon = np.concatenate([c[0] for c in chunks])
    lat = np.concatenate([c[1] for c in chunks])
    log.info("%d trips, %d sample points", len(trips), len(lon))

    # 2. observed anomaly composite at every point
    val, nscene, scenes = composite(cfg, lon, lat, months)
    scenes.to_csv(out_dir / "coolest_routes_scenes.csv", index=False)

    # 3. per trip: sweep the heat penalty, score the ORS sample on the same surface
    rows, front, ors_rows = [], [], []
    for t, gd in zip(trips, graphs):
        base = {k: t[k] for k in ("mode", "pair", "stratum")}
        if gd is None:
            rows.append({**base, "status": "no graph"})
            continue
        g, (a, b) = gd["g"], gd["slice"]
        v = val[a:b]
        unobserved = g.set_heat_from_points(v[:gd["n_edge_pts"]], gd["eidx"])
        # snap inside the largest connected component so start and end are linked
        comp = g.largest_component_mask()
        sub = np.where(comp)[0]

        def snap(pt):
            d = haversine(pt[0], pt[1], g.lon[sub], g.lat[sub])
            i = int(np.argmin(d))
            return int(sub[i]), float(d[i])
        (src, ds), (dst, dd) = snap(t["start"]), snap(t["end"])
        if max(ds, dd) > MAX_SNAP_M or src == dst:
            rows.append({**base, "status": f"snap {max(ds, dd):.0f} m"})
            continue
        paths = coolest_paths(g, src, dst)
        if not paths:
            rows.append({**base, "status": "no path"})
            continue
        short = paths[0]
        for p in paths:
            front.append({**base, "lam": p.lam, "length_m": round(p.length_m, 1),
                          "detour": round(p.length_m / short.length_m, 4),
                          "mean_anom_c": round(p.mean_heat_c, 3),
                          "cooling_c": round(short.mean_heat_c - p.mean_heat_c, 3)})

        # ORS candidates on the same observed surface
        ov, k = v[gd["n_edge_pts"]:], 0
        s_, w_, n_, e_ = trip_bbox(t["start"], t["end"])
        ors = []
        for i, ((coords, dist), n) in enumerate(zip(t["ors"], gd["ors_sizes"])):
            ors.append((dist, _route_heat(ov[k:k + n])))
            c = np.asarray(coords)
            inside = float(((c[:, 0] >= w_) & (c[:, 0] <= e_) & (c[:, 1] >= s_) & (c[:, 1] <= n_)).mean())
            ors_rows.append({**base, "route": f"R{i + 1}", "distance_m": round(dist, 1),
                             "mean_anom_c": round(ors[-1][1], 3) if np.isfinite(ors[-1][1]) else np.nan,
                             "share_inside_graph_area": round(inside, 3)})
            k += n
        ors_short = min(ors, key=lambda x: x[0])
        for row in ors_rows[-len(ors):]:
            row["detour"] = round(row["distance_m"] / ors_short[0], 4)
            row["cooling_c"] = (round(ors_short[1] - row["mean_anom_c"], 3)
                                if np.isfinite(ors_short[1]) else np.nan)
        r = {**base, "status": "ok", "n_nodes": len(g.lon), "n_edges": len(g.u),
             "unobserved_len_share": round(unobserved, 3), "snap_m": round(max(ds, dd), 1),
             "n_front": len(paths), "n_ors": len(ors),
             "graph_short_m": round(short.length_m, 1), "ors_short_m": round(ors_short[0], 1),
             "graph_short_anom_c": round(short.mean_heat_c, 3),
             "ors_short_anom_c": round(ors_short[1], 3) if np.isfinite(ors_short[1]) else np.nan}
        for cap in CAPS:
            tag = "inf" if cap is None else f"{cap:g}"
            el = [p for p in paths if cap is None or p.length_m <= cap * short.length_m + 1e-6]
            best = min(el, key=lambda p: p.mean_heat_c)
            r[f"graph_cool_{tag}_c"] = round(short.mean_heat_c - best.mean_heat_c, 3)
            r[f"graph_detour_{tag}"] = round(best.length_m / short.length_m, 3)
            oel = [h for d, h in ors if np.isfinite(h) and np.isfinite(ors_short[1])
                   and (cap is None or d <= cap * ors_short[0] + 1e-6)]
            r[f"ors_cool_{tag}_c"] = round(ors_short[1] - min(oel), 3) if oel else np.nan
        rows.append(r)

    ev = pd.DataFrame(rows)
    fr = pd.DataFrame(front)
    ev.to_csv(out_dir / "coolest_routes.csv", index=False)
    fr.to_csv(out_dir / "coolest_routes_front.csv", index=False)
    pd.DataFrame(ors_rows).to_csv(out_dir / "coolest_routes_ors.csv", index=False)
    return ev, fr


# ------------------------------------------------------------------ summaries

def summarise(ev: pd.DataFrame, out_dir: Path):
    ok = ev[ev["status"] == "ok"]
    rows = []
    for cap in CAPS:
        tag = "inf" if cap is None else f"{cap:g}"
        gc, oc = ok[f"graph_cool_{tag}_c"], ok[f"ors_cool_{tag}_c"]
        both = gc.notna() & oc.notna()
        rows.append({
            "cap": "none" if cap is None else f"{cap:g}x",
            "trips": len(ok),
            "graph_cooling_median_c": round(gc.median(), 3),
            "graph_cooling_p90_c": round(gc.quantile(0.9), 3),
            "graph_cooling_max_c": round(gc.max(), 3),
            "graph_share_ge_0.5c_pct": round(100 * (gc >= 0.5).mean(), 1),
            "graph_share_ge_1c_pct": round(100 * (gc >= 1.0).mean(), 1),
            "graph_detour_median": round(ok[f"graph_detour_{tag}"].median(), 3),
            "ors_cooling_median_c": round(oc.median(), 3),
            "ors_share_ge_1c_pct": round(100 * (oc >= 1.0).mean(), 1),
            "ors_captures_pct_of_graph": (round(100 * oc[both].sum() / gc[both].sum(), 1)
                                          if gc[both].sum() > 0 else np.nan),
        })
    s = pd.DataFrame(rows)
    s.to_csv(out_dir / "coolest_routes_summary.csv", index=False)
    return s


def weights_table(ev, fr, out_dir: Path, caps=(None, 1.3)):
    """Fixed-scale normalisation from the measured spread, then a weight sweep.

    Both scales come from the *uncapped* spread over all trips, so no route is filtered
    out before the weights are applied:

    heat term   = cooling_c / H,       H = 90th percentile of coolest-route cooling
    detour term = (detour - 1) / D,    D = 90th percentile of coolest-route detour - 1
    score       = w * (-heat term) + (1 - w) * detour term   (lower is better)

    Because both scales are fixed across trips, w maps to one exchange rate for every trip:
    a route is preferred if it cools by more than ((1-w)/w) * (H/D) degC per unit detour.
    The "none" rows are the result; a capped row set is kept only as a side-by-side
    comparison with the old 1.3x detour filter, using the same H and D.
    """
    ok = ev[ev["status"] == "ok"]
    H = max(float(ok["graph_cool_inf_c"].quantile(0.9)), 1e-3)
    D = max(float((ok["graph_detour_inf"] - 1).quantile(0.9)), 1e-3)
    f_all = fr.merge(ok[["mode", "pair"]], on=["mode", "pair"])
    rows = []
    for cap in caps:
        f = f_all if cap is None else f_all[f_all["detour"] <= cap + 1e-6]
        for w in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            sc = f.assign(score=w * (-f["cooling_c"] / H) + (1 - w) * (f["detour"] - 1) / D)
            pick = sc.loc[sc.groupby(["mode", "pair"])["score"].idxmin()]
            changed = pick["detour"] > 1 + 1e-6
            rows.append({
                "cap": "none" if cap is None else f"{cap:g}x",
                "w_heat": w, "w_detour": round(1 - w, 2),
                "heat_scale_c": round(H, 3), "detour_scale": round(D, 3),
                "breakeven_c_per_10pct_detour": round(((1 - w) / w) * (H / D) * 0.10, 3),
                "changed_pct": round(100 * changed.mean(), 1),
                "mean_cooling_c": round(pick["cooling_c"].mean(), 3),
                "mean_cooling_if_changed_c": (round(pick.loc[changed, "cooling_c"].mean(), 3)
                                              if changed.any() else 0.0),
                "mean_detour_pct": round(100 * (pick["detour"].mean() - 1), 2),
                "max_detour_pct": round(100 * (pick["detour"].max() - 1), 1),
            })
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "coolest_routes_weights.csv", index=False)
    return t


def figure(ev, fr, wt, fig_path: Path, ref_cap: float = 1.3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = ev[ev["status"] == "ok"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

    # (a) every trip's front
    # each trip's frontier: the most cooling available at or below each detour
    for _, g in fr.groupby(["mode", "pair"]):
        g = g.sort_values("detour")
        env = np.maximum.accumulate(g["cooling_c"].clip(lower=0).to_numpy())
        ax[0].step(100 * (g["detour"] - 1), env, where="post", color="0.45", lw=0.7, alpha=0.5)
    ax[0].axvline(100 * (ref_cap - 1), color="C3", ls="--", lw=1,
                  label=f"old detour cap {ref_cap:g}x (reference only)")
    ax[0].set(xlabel="detour vs graph-shortest (%)", ylabel="observed cooling vs shortest (°C)",
              title="(a) best cooling per detour, one line per trip")
    ax[0].legend(fontsize=8)

    # (b) what the ORS sample finds vs the coolest the graph allows, no cap
    gc, oc = ok["graph_cool_inf_c"], ok["ors_cool_inf_c"]
    m = max(gc.max(), oc.max(), 0.1)
    ax[1].scatter(gc, oc, s=14, alpha=0.7)
    ax[1].plot([0, m], [0, m], color="0.4", lw=0.8)
    ax[1].set(xlabel="coolest possible route (°C cooler than shortest)",
              ylabel="coolest ORS candidate (°C cooler than shortest)",
              title="(b) sampled vs coolest possible")

    # (c) the weight sweep under fixed normalisation, no filter
    w0 = wt[wt["cap"] == "none"]
    ax[2].plot(w0["w_heat"], w0["changed_pct"], "o-", label="trips rerouted (%)")
    ax[2].plot(w0["w_heat"], w0["mean_detour_pct"], "^--", color="C2", label="mean detour (%)")
    ax2 = ax[2].twinx()
    ax2.plot(w0["w_heat"], w0["mean_cooling_c"], "s-", color="C1",
             label="mean cooling, all trips (°C)")
    ax[2].set(xlabel="heat weight w (detour weight 1 - w)", ylabel="percent",
              title="(c) fixed-scale weights, no filters")
    ax2.set_ylabel("observed cooling vs shortest (°C)")
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["graphs", "score", "all"], default="all")
    ap.add_argument("--provider", default="freeroute")
    ap.add_argument("--months", type=int, nargs="+", default=[6, 7])
    ap.add_argument("--limit", type=int, default=None, help="only the first N trips (smoke test)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    trips = load_trips(cfg, args.provider)[:args.limit]
    log.info("%d cached trips", len(trips))
    if args.stage in ("graphs", "all"):
        stage_graphs(cfg, trips)
    if args.stage in ("score", "all"):
        out = cfg.path("reports", "tables_dir")
        ev, fr = stage_score(cfg, trips, tuple(args.months), out)
        s = summarise(ev, out)
        wt = weights_table(ev, fr, out)
        figure(ev, fr, wt, cfg.path("reports", "figures_dir") / "coolest_routes.png")
        log.info("\n%s\n\n%s", s.to_string(index=False), wt.to_string(index=False))


if __name__ == "__main__":
    main()
