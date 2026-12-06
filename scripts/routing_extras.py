"""Three checks on the routing results, computed from the saved candidate tables (no API calls,
no model runs):

1. Uncertainty: trip-level bootstrap intervals for the headline routing numbers.
2. Total exposure: the score uses a route's *average* heat, which rewards long detours through
   cool streets. Here the same picks are re-judged by heat dose, length x absolute surface
   temperature, to see whether a reroute lowers the heat a walker is exposed to in total.
3. Scale choice: the fixed scales are 90th percentiles of each trip's largest difference from
   the shortest route. Recomputing them at the 75th and 95th percentile shows how much the
   headline numbers depend on that choice.

    python -m scripts.routing_extras            # 20-feature tables (route_ranked*_v2.csv)
    python -m scripts.routing_extras --model base

Writes reports/tables/route_extras{_v2}.csv (one row per quantity) and prints it.
"""
import argparse

import numpy as np
import pandas as pd

from shadewalk.config import load_config

KEY = ["sample", "pair", "hour"]


def load(cfg, sfx):
    t = cfg.path("reports", "tables_dir")
    r = pd.concat([pd.read_csv(t / f"route_ranked{sfx}.csv").assign(sample="stratified"),
                   pd.read_csv(t / f"route_ranked_cross{sfx}.csv").assign(sample="cross")],
                  ignore_index=True).dropna(subset=["mean_lst_c", "distance_m"])
    short = r.loc[r.groupby(KEY)["distance_m"].idxmin()].set_index(KEY)
    idx = pd.MultiIndex.from_frame(r[KEY])
    r["cool"] = short["mean_lst_c"].reindex(idx).to_numpy() - r["mean_lst_c"].to_numpy()
    r["gain"] = r["shade_pct"].to_numpy() - short["shade_pct"].reindex(idx).to_numpy()
    r["det"] = r["distance_m"].to_numpy() / short["distance_m"].reindex(idx).to_numpy() - 1
    r["is_short"] = r.index.isin(r.groupby(KEY)["distance_m"].idxmin())
    return r


def scales_at(r, q):
    g = r.groupby(KEY)
    return {"heat_c": float(g["cool"].max().quantile(q)), "shade_pp": float(g["gain"].max().quantile(q)),
            "detour": float(g["det"].max().quantile(q))}


def picks(r, w, sc):
    s = (-w["heat"] * r["cool"] / sc["heat_c"] - w["no_shade"] * r["gain"] / sc["shade_pp"]
         + w["distance"] * r["det"] / sc["detour"])
    return r.loc[s.groupby([r[k] for k in KEY]).idxmin()]


def headline(r, p, scene_mean_c):
    moved = p[~p["is_short"]]
    coolest = r.loc[r.groupby(KEY)["mean_lst_c"].idxmin()]
    # heat dose relative to the shortest route: L (T0 + a) / (L_s (T0 + a_s))
    t0 = scene_mean_c
    a_short = p["mean_lst_c"] + p["cool"]
    dose = (1 + p["det"]) * (t0 + p["mean_lst_c"]) / (t0 + a_short)
    mv = dose[~p["is_short"]]
    return {
        "rerouted_pct": 100 * (~p["is_short"]).mean(),
        "all_extra_walk_pct": 100 * p["det"].mean(),
        "all_cooling_c": p["cool"].mean(),
        "rerouted_extra_walk_pct": 100 * moved["det"].mean() if len(moved) else 0.0,
        "rerouted_cooling_c": moved["cool"].mean() if len(moved) else 0.0,
        "coolest_is_shortest_pct": 100 * coolest["is_short"].mean(),
        "reroutes_lowering_dose_pct": 100 * (mv < 1).mean() if len(mv) else np.nan,
        "reroute_dose_change_pct": 100 * (mv.mean() - 1) if len(mv) else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=["base", "v2"], default="v2")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sfx = "_v2" if args.model == "v2" else ""
    sc_cfg = cfg["scoring"]["scales"]
    w = cfg["scoring"]["weights"]
    r = load(cfg, sfx)

    # typical June-July daytime scene mean LST: the absolute level the anomalies sit on
    d = pd.read_csv(cfg.path("data", "dataset_csv"), usecols=["granule", "scene_mean_c", "date"])
    d = d.groupby("granule").first()
    t0 = float(d.loc[pd.to_datetime(d["date"]).dt.month.isin([6, 7]), "scene_mean_c"].median())

    rows = []
    rng = np.random.default_rng(0)
    for name, sub in (("all", r), ("stratified", r[r["sample"] == "stratified"]),
                      ("cross", r[r["sample"] == "cross"])):
        base = headline(sub, picks(sub, w, sc_cfg), t0)
        # 1. trip-level bootstrap: resample trips with replacement, keep all their hours
        groups = [g for _, g in sub.groupby(["sample", "pair"])]
        boots = []
        for _ in range(args.boot):
            take = rng.integers(0, len(groups), len(groups))
            rb = pd.concat([groups[j].assign(pair=i) for i, j in enumerate(take)], ignore_index=True)
            boots.append(headline(rb, picks(rb, w, sc_cfg), t0))
        boots = pd.DataFrame(boots)
        for k, v in base.items():
            lo, hi = boots[k].quantile([0.025, 0.975])
            rows.append({"sample": name, "check": "bootstrap 95% CI (trips)", "quantity": k,
                         "value": round(v, 3), "lo": round(lo, 3), "hi": round(hi, 3)})

        # 3. scale percentile
        for q in (0.75, 0.9, 0.95):
            sc = scales_at(r, q)
            h = headline(sub, picks(sub, w, sc), t0)
            for k in ("rerouted_pct", "rerouted_extra_walk_pct", "rerouted_cooling_c"):
                rows.append({"sample": name, "check": f"scales at p{int(q * 100)}", "quantity": k,
                             "value": round(h[k], 3), "lo": np.nan, "hi": np.nan,
                             "note": f"heat {sc['heat_c']:.2f} C, shade {sc['shade_pp']:.2f} pts, "
                                     f"detour {100 * sc['detour']:.0f} %"})

    out = pd.DataFrame(rows)
    out["note"] = out.get("note", pd.Series(dtype=str)).fillna("")
    out.loc[out["quantity"].str.contains("dose"), "note"] = (
        f"dose = length x (T0 + anomaly), T0 = {t0:.1f} C (median June-July scene mean)")
    path = cfg.path("reports", "tables_dir") / f"route_extras{sfx}.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(out.to_string(index=False))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
