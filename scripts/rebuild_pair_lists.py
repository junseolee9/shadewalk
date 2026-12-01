"""Rebuild the route pair lists from the route cache (when data/processed was not shared).

    python -m scripts.rebuild_pair_lists [--provider freeroute]

evaluate_routes writes data/processed/route_pairs_{provider}_{mode}.csv when it first
fetches routes, but data/processed is not in git. The cache *is*, and every cached file
holds its pair's routes, so the list can be recovered:

  - endpoints: first and last coordinate of the first cached route. These are the points
    the directions service snapped to, typically within a few metres of the sampled ones.
  - stratum: pair ids were assigned per attempt, class by class in STRATA order, and only
    pairs with at least two routes were kept. The surviving ids, in order, therefore fill
    low / mid / high in equal blocks for the stratified design; "cross" is one class.
  - canopy columns: re-sampled from the 100 m canopy raster at the endpoints.

The stratum assignment is checked against the canopy at both endpoints and reported.
Existing lists are never overwritten.
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd

from scripts.evaluate_routes import STRATA, _pair_row, pairs_path
from shadewalk.config import load_config
from shadewalk.landcover import LandCover
from shadewalk.routing import haversine

log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default="freeroute")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    root = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes" / args.provider
    lc = LandCover.from_config(cfg)
    for mode in ("stratified", "cross"):
        out = pairs_path(cfg, args.provider, mode)
        if out.exists():
            log.info("%s exists, left alone", out)
            continue
        kept = []
        for f in sorted((root / mode).glob("pair_*.json")):
            d = json.loads(f.read_text())
            if d.get("error") or len(d.get("routes", [])) < 2:
                continue
            c = d["routes"][0]["coords"]
            kept.append((int(f.stem.split("_")[1]), tuple(c[0]), tuple(c[-1])))
        if mode == "stratified":
            per = len(kept) // len(STRATA)
            labels = [STRATA[min(i // per, len(STRATA) - 1)][0] for i in range(len(kept))]
        else:
            labels = ["cross"] * len(kept)
        rows = []
        for (pair, a, b), lab in zip(kept, labels):
            ca = float(lc.features(np.array([a[0]]), np.array([a[1]]))["canopy_100m"][0])
            cb = float(lc.features(np.array([b[0]]), np.array([b[1]]))["canopy_100m"][0])
            d = float(haversine(a[0], a[1], b[0], b[1])) / 1000
            rows.append(_pair_row(pair, lab, (a[0], a[1], ca), (b[0], b[1], cb), d))
        df = pd.DataFrame(rows)
        # check: stratified endpoints should sit inside their stratum's canopy band
        if mode == "stratified":
            bands = {s: (lo, hi) for s, lo, hi in STRATA}
            inside = [bands[r.stratum][0] <= r.start_canopy_100m < bands[r.stratum][1]
                      and bands[r.stratum][0] <= r.end_canopy_100m < bands[r.stratum][1]
                      for r in df.itertuples()]
            df["endpoints_in_band"] = inside
            log.info("%s: %d pairs, strata %s; both endpoints in their canopy band: %d/%d",
                     mode, len(df), df["stratum"].value_counts().to_dict(), sum(inside), len(df))
        else:
            log.info("%s: %d pairs", mode, len(df))
        df.to_csv(out, index=False)
        log.info("  -> %s", out)
    lc.close()


if __name__ == "__main__":
    main()
