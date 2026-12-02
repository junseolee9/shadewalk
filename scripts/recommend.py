"""Step 3: recommend a walking route for the current time of day (system clock, LA time).

    python -m scripts.recommend --start "34.0224,-118.2851" --end "34.0522,-118.2437"
    python -m scripts.recommend --start "USC Village" --end "Grand Park Los Angeles"
    python -m scripts.recommend --start ... --end ... --model v2 --when "2026-07-15 13:30"

Points are "lat,lon" or a place name (geocoded through openrouteservice).
"""
import argparse
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from shadewalk import model
from shadewalk.config import load_config
from shadewalk.landcover import LandCover
from shadewalk.recommend import Recommender
from shadewalk.routing import ORSClient

LATLON = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


def parse_point(text: str, router: ORSClient, cfg) -> tuple[float, float]:
    m = LATLON.match(text)
    if m:
        lat, lon = float(m[1]), float(m[2])
        return lon, lat
    return router.geocode(text, cfg.bbox)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", choices=["base", "v2"], default="base",
                    help="v2 = the 20-feature model (buildings, weather, terrain)")
    ap.add_argument("--when", default=None,
                    help='date and time of the walk, LA local, "YYYY-MM-DD HH:MM" (default: now). '
                         "Only the v2 model uses the date (that day's weather).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.model == "v2":
        cfg["model"]["path"] = cfg["model"]["v2_path"]
    when = None
    if args.when:
        when = datetime.strptime(args.when, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(cfg["timezone"]))
    router = ORSClient(cfg)
    lc = LandCover.from_config(cfg)
    try:
        rec = Recommender(cfg, model.load(cfg), router, lc).recommend(
            parse_point(args.start, router, cfg), parse_point(args.end, router, cfg), now=when
        )
        print(rec.summary())
    finally:
        lc.close()


if __name__ == "__main__":
    main()
