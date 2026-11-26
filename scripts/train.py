"""Step 2: train the Random Forest LST model and compare it with linear regression.

    python -m scripts.train                                   # shipped model -> models/rf_lst.joblib
    python -m scripts.train --groups base canopy_hr --v2      # -> models/rf_v2.joblib (+ metrics_v2.json)

`--groups` picks feature groups (see `features.groups` in config.yaml and
shadewalk/feature_groups.py); anything beyond `base` is read from the augmented table
written by scripts.add_features. `--drop` removes single columns (e.g. `--drop lat lon`).
`--v2` writes to models/rf_v2.joblib and models/metrics_v2.json so the shipped model and
its metrics are never overwritten.
"""
import argparse
import json

import pandas as pd

from shadewalk import model
from shadewalk.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--groups", nargs="*", default=None, help="feature groups (default: config)")
    ap.add_argument("--drop", nargs="*", default=[], help="columns to leave out")
    ap.add_argument("--v2", action="store_true", help="save as models/rf_v2.joblib + metrics_v2.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    f = cfg["features"]
    if args.groups is not None:
        f["groups"] = args.groups
    if args.drop:
        f["drop"] = args.drop
    if args.v2:
        mp = cfg.path("model", "path")
        cfg["model"]["path"] = str(mp.with_name("rf_v2.joblib"))
        cfg["model"]["metrics_path"] = str(cfg.path("model", "metrics_path").with_name("metrics_v2.json"))

    extra = [g for g in (f.get("groups") or ["base"]) if g != "base"]
    src = cfg.path("features", "augmented_csv") if extra else cfg.path("data", "dataset_csv")
    df = pd.read_csv(src)
    rf, metrics = model.train(df, cfg)
    metrics["groups"] = f.get("groups") or ["base"]
    metrics["dropped_columns"] = args.drop
    model.save(rf, metrics, cfg)
    print(json.dumps(metrics, indent=2))
    print(f"Model saved -> {cfg.path('model', 'path')}")


if __name__ == "__main__":
    main()
