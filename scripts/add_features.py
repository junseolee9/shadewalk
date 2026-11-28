"""Add the extra feature groups to training.csv (same rows, new columns).

    python -m scripts.fetch_layers lariac && python -m scripts.fetch_layers buildings \
        && python -m scripts.fetch_layers openmeteo        # one-off downloads
    python -m scripts.add_features --build-rasters         # -> data/processed/training_features.csv

The target, the rows, the split and the seeds are untouched: this only joins columns
computed from each row's lon/lat and overpass time. Also writes results/feature_stats.csv
(NaN rate, mean, std, min, max, Pearson r with dLST per new column).
"""
import argparse
import logging

import pandas as pd

from shadewalk.config import PROJECT_ROOT, load_config
from shadewalk.feature_groups import BUILDERS, GROUP_COLUMNS, add_groups, build_window_rasters


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--groups", nargs="*", default=list(BUILDERS), help="groups to add (default: all)")
    ap.add_argument("--build-rasters", action="store_true",
                    help="(re)build the 10 m window rasters from the fetched LA County layers first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)

    if args.build_rasters:
        for k, p in build_window_rasters(cfg).items():
            print(f"  {k:20} -> {p.relative_to(PROJECT_ROOT)}")

    src = pd.read_csv(cfg.path("data", "dataset_csv"))
    dst = cfg.path("features", "augmented_csv")
    # Start from the existing augmented table when it holds the same rows, so adding one
    # group keeps every other group's columns instead of rebuilding from training.csv.
    base = src
    if dst.exists():
        prev = pd.read_csv(dst)
        key = ["granule", "lat", "lon", "dlst_c"]
        if len(prev) == len(src) and prev[key].equals(src[key]):
            base = prev
        else:
            print(f"{dst.name} has different rows from training.csv; rebuilding it from scratch")
    out = add_groups(base, cfg, args.groups)
    assert len(out) == len(src) and out["dlst_c"].equals(src["dlst_c"]), "rows or target changed"
    out.to_csv(dst, index=False)
    print(f"Saved {len(out):,} rows (no rows dropped) -> {dst}")

    rows = []
    for g in [g for g in GROUP_COLUMNS if all(c in out.columns for c in GROUP_COLUMNS[g])]:
        for c in GROUP_COLUMNS[g]:
            v = out[c]
            rows.append({"group": g, "feature": c, "n": len(v), "nan_rate": round(v.isna().mean(), 4),
                         "mean": round(v.mean(), 3), "std": round(v.std(), 3),
                         "min": round(v.min(), 3), "max": round(v.max(), 3),
                         "pearson_r_dlst": round(v.corr(out["dlst_c"]), 3)})
    stats = pd.DataFrame(rows)
    res = PROJECT_ROOT / "results"
    res.mkdir(exist_ok=True)
    stats.to_csv(res / "feature_stats.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
