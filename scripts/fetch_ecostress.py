"""Download the ECOSTRESS LST tiles over the LA box from NASA Earthdata.

    python -m scripts.fetch_ecostress --list                  # count files, no login needed
    python -m scripts.fetch_ecostress                         # June-July 2026, daytime
    python -m scripts.fetch_ecostress --start 2026-06-01 --end 2026-08-31

Granules are found with NASA's public CMR search (no login). The files themselves need an
Earthdata login: generate a token at https://urs.earthdata.nasa.gov (Profile -> Generate
Token) and put it in .env as EARTHDATA_TOKEN=... . Files land in data/raw/ecostress, which
is where config.yaml expects them. Existing files are skipped, so a re-run resumes.
"""
import argparse
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from shadewalk.config import load_config

log = logging.getLogger(__name__)
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
LAYERS = ("LST", "QC", "cloud", "water", "LST_err", "height")
UA = {"User-Agent": "shadewalk-research/0.1"}


def find_links(cfg, start, end):
    b = cfg["bbox"]
    tz = ZoneInfo(cfg["timezone"])
    d0, d1 = cfg["daytime"]["start_hour"], cfg["daytime"]["end_hour"]
    params = {"short_name": "ECO_L2T_LSTE", "version": "002", "page_size": 2000,
              "bounding_box": f'{b["min_lon"]},{b["min_lat"]},{b["max_lon"]},{b["max_lat"]}',
              "temporal": f"{start}T00:00:00Z,{end}T23:59:59Z"}
    r = requests.get(CMR, params=params, headers=UA, timeout=60)
    r.raise_for_status()
    links, n_day = [], 0
    for e in r.json()["feed"]["entry"]:
        t = datetime.fromisoformat(e["time_start"].replace("Z", "+00:00")).astimezone(tz)
        if not d0 <= t.hour < d1:
            continue
        n_day += 1
        links += [l["href"] for l in e.get("links", [])
                  if l["href"].startswith("https") and
                  any(l["href"].endswith(f"_{x}.tif") for x in LAYERS)]
    return n_day, sorted(set(links))


class TransientError(Exception):
    pass


def _download(s, url, f):
    with s.get(url, stream=True, timeout=120) as r:
        if r.status_code in (401, 403):
            raise SystemExit(f"Earthdata refused the token ({r.status_code}); "
                             "check it has not expired and that LP DAAC access is approved")
        if r.status_code in (429, 500, 502, 503, 504):
            raise TransientError(f"HTTP {r.status_code}")
        r.raise_for_status()
        if "text/html" in r.headers.get("content-type", ""):
            raise SystemExit("got a login page instead of a GeoTIFF; the token was not accepted")
        tmp = f.with_suffix(".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        tmp.replace(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-07-31")
    ap.add_argument("--list", action="store_true", help="only count what would be downloaded")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()                       # also loads .env
    n_day, links = find_links(cfg, args.start, args.end)
    log.info("%d daytime granules, %d files", n_day, len(links))
    if args.list:
        return
    token = os.environ.get("EARTHDATA_TOKEN")
    if not token:
        raise SystemExit("EARTHDATA_TOKEN is not set: add it to .env (see this script's docstring)")

    out = cfg.path("data", "ecostress_dir")
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({**UA, "Authorization": f"Bearer {token}"})
    done = skipped = 0
    for i, url in enumerate(links, 1):
        f = out / url.rsplit("/", 1)[1]
        if f.exists() and f.stat().st_size > 0:
            skipped += 1
            continue
        for attempt in range(6):                  # LP DAAC returns the odd 502/503
            try:
                _download(s, url, f)
                break
            except (requests.ConnectionError, requests.Timeout, TransientError) as e:
                if attempt == 5:
                    raise
                wait = 5 * 2 ** attempt
                log.warning("  %s (%s), retrying in %d s", f.name, e, wait)
                time.sleep(wait)
        done += 1
        if i % 25 == 0 or i == len(links):
            log.info("  %d/%d (%d downloaded, %d already present)", i, len(links), done, skipped)
    log.info("files in %s", out)


if __name__ == "__main__":
    main()
