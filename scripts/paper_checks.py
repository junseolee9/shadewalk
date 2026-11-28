"""Regenerate the numbers the report quotes outside the other tables.

    python -m scripts.paper_checks

Everything the paper claims should be traceable to a file in reports/tables/ (or to
models/metrics.json for the shipped model). Four claims had no such file, so they live
here: the variance decomposition, the canopy correlations, the building-shadow ablation
that was measured, found not to help, and left out of the shipped feature list, and the
endpoint-canopy contrast of the route pairs (the within-stratum pair lists predate the
per-endpoint columns, so their contrast is recovered from the rasters here).

Writes reports/tables/paper_checks.csv, shadow_ablation.csv and route_contrast.csv.
"""
import logging

import numpy as np
import pandas as pd

from shadewalk.config import load_config
from shadewalk.landcover import LandCover
from shadewalk.model import cross_validate, model_factories

log = logging.getLogger(__name__)

SHIPPED = ["lat", "lon", "canopy_100m", "impervious_100m", "elevation_m", "hour"]
# the nine columns that were computed before the ablation cut three of them
NINE = ["lat", "lon", "canopy_pct", "impervious_pct", "canopy_100m", "impervious_100m",
        "elevation_m", "dist_coast_km", "hour"]


def variance_decomposition(df):
    """Share of LST variance that is between scenes rather than within one scene."""
    total = df["lst_c"].var()
    within = ((df.groupby("granule")["lst_c"].transform("mean") - df["lst_c"]) ** 2).sum() / (len(df) - 1)
    return 100 * (total - within) / total, 100 * within / total


def strict_r2(df, features, cfg, model="RandomForest"):
    s = cross_validate(model_factories(cfg)[model], df.dropna(subset=features + ["dlst_c"]),
                       features, "dlst_c", "spatial_temporal", cfg, 3)
    return s["r2_mean"], s["r2_std"]


def subsample(df, n, seed):
    """Granule-stratified subsample, matching scripts.robustness."""
    if len(df) <= n:
        return df
    per = max(1, n // df["granule"].nunique())
    return (df.groupby("granule", group_keys=False)[list(df.columns)]
              .apply(lambda g: g.sample(min(len(g), per), random_state=seed))
              .reset_index(drop=True))


def route_contrast(cfg, out):
    """Endpoint canopy contrast per route-pair group, and how well it predicts the cooling
    a candidate pool offers. The stratified pair list predates the per-endpoint columns, so
    its endpoints are re-sampled from the canopy raster; the cross list already carries them.
    """
    base = cfg.path("data", "dataset_csv").parent
    groups = {"within-stratum": ("route_pairs_freeroute_stratified.csv", "route_eval.csv"),
              "cross": ("route_pairs_freeroute_cross.csv", "route_eval_cross.csv")}
    lc, rows, joined = LandCover.from_config(cfg), [], []
    try:
        for label, (pair_csv, eval_csv) in groups.items():
            p, ev = pd.read_csv(base / pair_csv), pd.read_csv(out / eval_csv)
            if "canopy_contrast_pp" not in p:
                c1 = lc.features(p["start_lon"].to_numpy(), p["start_lat"].to_numpy())["canopy_100m"]
                c2 = lc.features(p["end_lon"].to_numpy(), p["end_lat"].to_numpy())["canopy_100m"]
                p["canopy_contrast_pp"] = np.abs(c1 - c2)
                p["mean_canopy_100m"] = (c1 + c2) / 2
            m = ev.merge(p[["pair", "canopy_contrast_pp", "mean_canopy_100m"]].rename(
                columns={"canopy_contrast_pp": "contrast", "mean_canopy_100m": "level"}),
                on="pair", suffixes=("", "_pair"))
            joined.append(m.assign(group=label))
            rows.append({"group": label, "pair_hours": len(m),
                         "contrast_pp": round(m["contrast"].mean(), 2),
                         "available_c": round(m["best_available_drop_c"].mean(), 3),
                         "eligible_available_c": round(m["best_eligible_drop_c"].mean(), 3),
                         "changed_share": round(m["changed"].mean(), 3)})
    finally:
        lc.close()
    all_ = pd.concat(joined, ignore_index=True)
    for name, col in (("contrast", "contrast"), ("canopy level", "level")):
        rows.append({"group": f"corr({name}, available) [both groups]",
                     "available_c": round(all_[col].corr(all_["best_available_drop_c"]), 3),
                     "eligible_available_c": round(all_[col].corr(all_["best_eligible_drop_c"]), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "route_contrast.csv", index=False)
    return df


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    out = cfg.path("reports", "tables_dir")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg.path("data", "dataset_csv"))

    between, within = variance_decomposition(df)
    rows = [
        {"claim": "LST variance between scenes (%)", "value": round(between, 1)},
        {"claim": "LST variance within scenes (%)", "value": round(within, 1)},
        {"claim": "corr(canopy_100m, dlst_c)", "value": round(df["canopy_100m"].corr(df["dlst_c"]), 4)},
        {"claim": "corr(canopy_pct, dlst_c)", "value": round(df["canopy_pct"].corr(df["dlst_c"]), 4)},
        {"claim": "dlst_c sd (C)", "value": round(df["dlst_c"].std(), 3)},
        {"claim": "coldest pixel after cleaning (C)", "value": round(df["lst_c"].min(), 2)},
        {"claim": "coldest scene mean after cleaning (C)", "value": round(df["scene_mean_c"].min(), 2)},
    ]

    # the non-nested ("shortcut") baseline the nested search in scripts.robustness is
    # compared against, on the same granule-stratified subsample that run used
    sub = subsample(df, cfg["model"].get("grid_rows", 60000), cfg["preprocess"]["random_seed"])
    r2, sd = strict_r2(sub, NINE, cfg)
    rows.append({"claim": "RF strict R2, nine features, tuning subsample", "value": round(r2, 4)})
    pd.DataFrame(rows).to_csv(out / "paper_checks.csv", index=False)
    log.info("\n%s", pd.DataFrame(rows).to_string(index=False))

    shadow = []
    for name, feats in (("shipped (6)", SHIPPED),
                        ("+ sun_exposed_100m (7)", SHIPPED + ["sun_exposed_100m"])):
        r2, sd = strict_r2(df, feats, cfg)
        shadow.append({"feature_set": name, "n_features": len(feats),
                       "r2_mean": round(r2, 4), "r2_std": round(sd, 4)})
    pd.DataFrame(shadow).to_csv(out / "shadow_ablation.csv", index=False)
    log.info("\n%s", pd.DataFrame(shadow).to_string(index=False))

    log.info("\n%s", route_contrast(cfg, out).to_string(index=False))
    log.info("\nTables -> %s", out)


if __name__ == "__main__":
    main()
