"""One-off downloads for the extra feature groups (see `features.groups` in config.yaml).

    python -m scripts.fetch_layers lariac      # LA County 1 m canopy + land cover -> 10 m fractions
    python -m scripts.fetch_layers buildings   # LA County building outlines -> 10 m rasters
    python -m scripts.fetch_layers openmeteo   # ERA5 hourly weather grid for every scene date

Every step is resumable: finished tiles / pages / API responses are kept on disk, so a
rerun only fetches what is missing and the tables can be re-derived offline.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from shadewalk.config import load_config

log = logging.getLogger(__name__)

TILE_M = 4000          # the county ImageServer fails on exports larger than ~4000 x 4000 px
AGG = 10               # 1 m pixels per 10 m output cell
GRID_CRS = "EPSG:26911"


def utm_bounds(cfg, pad_m=300.0):
    """The LA box in UTM 11N, padded so 150 m windows at the edge still have neighbours,
    and snapped to whole tiles."""
    from rasterio.warp import transform_bounds
    b = cfg.bbox
    l, s, r, t = transform_bounds("EPSG:4326", GRID_CRS, b.min_lon, b.min_lat, b.max_lon, b.max_lat)
    l, s = np.floor((l - pad_m) / TILE_M) * TILE_M, np.floor((s - pad_m) / TILE_M) * TILE_M
    r, t = np.ceil((r + pad_m) / TILE_M) * TILE_M, np.ceil((t + pad_m) / TILE_M) * TILE_M
    return int(l), int(s), int(r), int(t)


def _get(url, params, tries=8, timeout=300):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):   # a TIFF, not an error page
                return r.content
            err = f"HTTP {r.status_code}, {len(r.content)} bytes"
        except requests.RequestException as e:
            err = str(e)
        time.sleep(min(10 * (k + 1), 60))   # the county server returns 504s under load; back off
    raise RuntimeError(f"export failed after {tries} tries: {err}")


def _export(service, x0, y0):
    import rasterio
    from rasterio.io import MemoryFile
    raw = _get(f"{service}/exportImage", {
        "bbox": f"{x0},{y0},{x0 + TILE_M},{y0 + TILE_M}", "bboxSR": 26911, "imageSR": 26911,
        "size": f"{TILE_M},{TILE_M}", "format": "tiff", "pixelType": "U8", "noData": 0,
        "interpolation": "RSP_NearestNeighbor", "f": "image"})
    with MemoryFile(raw) as mf, mf.open() as ds:
        assert ds.res == (1.0, 1.0), ds.res
        return ds.read(1)


def _block_count(mask):
    """Number of True pixels in each AGG x AGG block."""
    h, w = mask.shape
    return mask.reshape(h // AGG, AGG, w // AGG, AGG).sum(axis=(1, 3))


# LARIAC 2017 land-cover classes (raster attribute table of LARIAC5/LANDCOVER_2017)
LC_CLASSES = {1: "tree", 2: "grass_shrub", 3: "bare", 4: "water", 5: "buildings",
              6: "roads", 7: "other_paved", 8: "tall_shrubs"}
LARIAC_BANDS = [f"lc_{v}" for v in LC_CLASSES.values()] + ["canopy2024"]


def lariac_tile(cfg, x0, y0, tile_dir: Path):
    out = tile_dir / f"{x0}_{y0}.npy"
    if out.exists():
        return "cached"
    ex = cfg["features"]["sources"]
    lc = _export(ex["landcover_service"], x0, y0)
    covered = lc > 0
    n = TILE_M // AGG
    bands = np.full((len(LARIAC_BANDS), n, n), 255, np.uint8)
    if covered.any():
        # 2024 canopy encodes only "canopy" (1); everything else, inside or outside the
        # county, comes back as nodata. The land-cover layer covers the county wall to wall,
        # so its footprint decides where 0 % canopy is a real value.
        can = _export(ex["canopy_service"], x0, y0) == 1
        valid = _block_count(covered)
        ok = valid >= 0.5 * AGG * AGG            # at least half the 10 m cell inside the county
        denom = np.maximum(valid, 1)
        for i, v in enumerate(LC_CLASSES):
            bands[i][ok] = np.round(100 * _block_count(lc == v) / denom)[ok]
        bands[-1][ok] = np.round(100 * _block_count(can & covered) / denom)[ok]
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, bands)
    tmp.rename(out)            # atomic, so an interrupted run never leaves a half tile
    return "covered" if covered.any() else "outside"


def write_mosaic(tiles: dict, bounds, names, out_dir: Path, nodata):
    """Stitch per-tile (bands, n, n) arrays into one GeoTIFF per band on the 10 m grid."""
    import rasterio
    from rasterio.transform import from_origin
    l, s, r, t = bounds
    W, H = (r - l) // AGG, (t - s) // AGG
    n = TILE_M // AGG
    arrs = {k: np.full((H, W), nodata, dtype=v) for k, v in names.items()}
    for (x0, y0), bands in tiles.items():
        c, rr = (x0 - l) // AGG, (t - (y0 + TILE_M)) // AGG
        for i, k in enumerate(names):
            arrs[k][rr:rr + n, c:c + n] = bands[i]
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, a in arrs.items():
        with rasterio.open(out_dir / f"{k}.tif", "w", driver="GTiff", width=W, height=H, count=1,
                           dtype=a.dtype, crs=GRID_CRS, transform=from_origin(l, t, AGG, AGG),
                           nodata=nodata, compress="deflate", tiled=True) as ds:
            ds.write(a, 1)
    return W, H


def fetch_lariac(cfg, workers=2):
    bounds = utm_bounds(cfg)
    l, s, r, t = bounds
    tile_dir = cfg.path("features", "sources", "lariac_tiles_dir")
    tile_dir.mkdir(parents=True, exist_ok=True)
    xy = [(x, y) for y in range(s, t, TILE_M) for x in range(l, r, TILE_M)]
    log.info("LARIAC: %d tiles of %d m over %s", len(xy), TILE_M, bounds)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for (x, y), st in zip(xy, ex.map(lambda p: lariac_tile(cfg, *p, tile_dir), xy)):
            done += 1
            if done % 10 == 0 or st != "cached":
                log.info("  %3d/%d  tile %d,%d  %s", done, len(xy), x, y, st)
    tiles = {p: np.load(tile_dir / f"{p[0]}_{p[1]}.npy") for p in xy}

    # The 2017 land cover skips the Angeles National Forest (federal land), but the 2024
    # canopy layer covers the whole county (it merges 2023 Forest Service lidar). So canopy
    # is masked by the county boundary, and wherever the county extends past the land-cover
    # footprint its fraction is recomputed over the full 10 m cell.
    county = county_mask(cfg, bounds)
    n = TILE_M // AGG
    ci = LARIAC_BANDS.index("canopy2024")
    def window(p):
        c, rr = (p[0] - l) // AGG, (t - (p[1] + TILE_M)) // AGG
        return county[rr:rr + n, c:c + n]

    need = [p for p, bands in tiles.items() if (window(p) & (bands[ci] == 255)).any()]
    log.info("canopy: %d tiles extend past the land-cover footprint; fetching full canopy", len(need))
    def attempt(p):
        try:
            _canopy_full(cfg, *p, tile_dir)
            return None
        except RuntimeError as e:
            return p, str(e)

    for rnd in range(3):            # failed tiles are retried in later rounds, not fatal at once
        with ThreadPoolExecutor(workers) as ex:
            failed = [f for f in ex.map(attempt, need) if f]
        log.info("  canopy patches round %d: %d/%d ok", rnd + 1, len(need) - len(failed), len(need))
        if not failed:
            break
        need = [p for p, _ in failed]
        time.sleep(60)
    else:
        raise RuntimeError(f"{len(failed)} canopy tiles still failing, e.g. {failed[0]}; rerun to resume")
    patched = 0
    for p, bands in tiles.items():
        cm = window(p)
        gap = cm & (bands[ci] == 255)
        if gap.any():
            bands[ci][gap] = _canopy_full(cfg, *p, tile_dir)[gap]
            patched += 1
        bands[ci][~cm] = 255
    log.info("canopy: %d tiles patched where the county extends past the land-cover footprint", patched)

    out_dir = cfg.path("features", "sources", "lariac_dir")
    W, H = write_mosaic(tiles, bounds, {b: np.uint8 for b in LARIAC_BANDS}, out_dir, 255)
    _write_grid(county.astype(np.uint8), bounds, out_dir / "county.tif")
    log.info("LARIAC 10 m rasters (%d x %d) -> %s", W, H, out_dir)


def _write_grid(a, bounds, path, nodata=None):
    import rasterio
    from rasterio.transform import from_origin
    l, s, r, t = bounds
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[1], height=a.shape[0], count=1,
                       dtype=a.dtype, crs=GRID_CRS, transform=from_origin(l, t, AGG, AGG),
                       nodata=nodata, compress="deflate", tiled=True) as ds:
        ds.write(a, 1)


def county_mask(cfg, bounds) -> np.ndarray:
    """LA County boundary rasterised onto the 10 m grid (cell centre inside -> True)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from rasterio.warp import transform_geom
    p = cfg.path("features", "sources", "county_boundary")
    if not p.exists():
        r = requests.get(cfg["features"]["sources"]["county_boundary_service"] + "/query",
                         params={"where": "1=1", "outSR": 4326, "f": "geojson"}, timeout=120)
        r.raise_for_status()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(r.text)
    geoms = [transform_geom("EPSG:4326", GRID_CRS, f["geometry"]) for f in json.loads(p.read_text())["features"]]
    l, s, r_, t = bounds
    W, H = (r_ - l) // AGG, (t - s) // AGG
    return rasterize(geoms, out_shape=(H, W), transform=from_origin(l, t, AGG, AGG), fill=0,
                     default_value=1, dtype="uint8").astype(bool)


def _canopy_full(cfg, x0, y0, tile_dir):
    """2024 canopy % over every 1 m pixel of each 10 m cell (no land-cover mask)."""
    out = tile_dir / f"{x0}_{y0}_canopy_full.npy"
    if not out.exists():
        can = _export(cfg["features"]["sources"]["canopy_service"], x0, y0) == 1
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, np.round(100 * _block_count(can) / (AGG * AGG)).astype(np.uint8))
        tmp.rename(out)
    return np.load(out)


FT = 0.3048
BUILDING_BANDS = {"bld_count": np.float32, "bld_area_m2": np.float32, "bld_height_area": np.float32}


def _building_page(url, lo, hi, page_dir: Path):
    out = page_dir / f"{lo}.npy"
    if out.exists():
        return
    params = {"where": f"OBJECTID>={lo} AND OBJECTID<{hi} AND CODE='Building'",
              "outFields": "HEIGHT,AREA", "returnGeometry": "false", "returnCentroid": "true",
              "outSR": 26911, "f": "json"}
    for k in range(5):
        try:
            d = requests.get(f"{url}/query", params=params, timeout=120).json()
            if "features" in d:
                break
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (k + 1))
    else:
        raise RuntimeError(f"building page {lo} failed")
    rows = [(f["centroid"]["x"], f["centroid"]["y"], (f["attributes"]["AREA"] or 0) * FT * FT,
             np.nan if f["attributes"]["HEIGHT"] is None else f["attributes"]["HEIGHT"] * FT)
            for f in d["features"] if f.get("centroid")]
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, np.array(rows, dtype=np.float64).reshape(-1, 4))
    tmp.rename(out)


def fetch_buildings(cfg, workers=4, page=2000):
    """LA County 2020 building outlines (CODE = 'Building'; courtyards and free-standing
    solar canopies excluded) reduced to centroid, footprint area (m2) and height (m), then
    binned onto the same 10 m grid as the LARIAC rasters:
      bld_count        buildings whose centroid falls in the cell
      bld_area_m2      their summed footprint area
      bld_height_area  sum of area x height, so window sums give an area-weighted mean height
    Counting by centroid smears a large footprint into one cell; at the 100 m windows the
    features use, that error is small.
    """
    src = cfg["features"]["sources"]
    url = src["buildings_service"]
    page_dir = cfg.path("features", "sources", "buildings_pages_dir")
    page_dir.mkdir(parents=True, exist_ok=True)
    max_id = requests.get(f"{url}/query", params={
        "where": "1=1", "f": "json", "outStatistics": json.dumps(
            [{"statisticType": "max", "onStatisticField": "OBJECTID", "outStatisticFieldName": "m"}])},
        timeout=120).json()["features"][0]["attributes"]["m"]
    starts = list(range(1, max_id + 1, page))
    log.info("buildings: %d pages of %d ids", len(starts), page)
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(lambda lo: _building_page(url, lo, lo + page, page_dir), starts), 1):
            if i % 100 == 0:
                log.info("  %d/%d pages", i, len(starts))
    b = np.concatenate([np.load(page_dir / f"{lo}.npy") for lo in starts])
    log.info("  %d buildings, %.1f%% with a height", len(b), 100 * np.isfinite(b[:, 3]).mean())

    l, s, r, t = utm_bounds(cfg)
    W, H = (r - l) // AGG, (t - s) // AGG
    col = ((b[:, 0] - l) // AGG).astype(int)
    row = ((t - b[:, 1]) // AGG).astype(int)
    ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    col, row, b = col[ok], row[ok], b[ok]
    hk = np.isfinite(b[:, 3])
    grids = {k: np.zeros((H, W), v) for k, v in BUILDING_BANDS.items()}
    np.add.at(grids["bld_count"], (row, col), 1)
    np.add.at(grids["bld_area_m2"], (row, col), b[:, 2])
    # height-weighted area only from buildings that have a height; unknown heights add nothing
    np.add.at(grids["bld_height_area"], (row[hk], col[hk]), b[hk, 2] * b[hk, 3])
    grids["bld_area_h_m2"] = np.zeros((H, W), np.float32)   # area of buildings with a height
    np.add.at(grids["bld_area_h_m2"], (row[hk], col[hk]), b[hk, 2])

    import rasterio
    from rasterio.transform import from_origin
    out_dir = cfg.path("features", "sources", "buildings_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, a in grids.items():
        with rasterio.open(out_dir / f"{k}.tif", "w", driver="GTiff", width=W, height=H, count=1,
                           dtype="float32", crs=GRID_CRS, transform=from_origin(l, t, AGG, AGG),
                           compress="deflate", tiled=True) as ds:
            ds.write(a.astype("float32"), 1)
    log.info("building rasters (%d x %d) -> %s", W, H, out_dir)


OPENMETEO_VARS = ["temperature_2m", "shortwave_radiation", "relative_humidity_2m", "wind_speed_10m"]


def openmeteo_grid(cfg):
    """ERA5 is ~0.25 deg, so a coarse grid covering the box (plus one step of margin for
    interpolation) is all the information there is; querying per pixel would only repeat it."""
    step = cfg["features"]["sources"]["openmeteo_grid_deg"]
    b = cfg.bbox
    lats = np.arange(np.floor(b.min_lat / step) * step, b.max_lat + step, step)
    lons = np.arange(np.floor(b.min_lon / step) * step, b.max_lon + step, step)
    return np.round(lats, 4), np.round(lons, 4)


def fetch_openmeteo(cfg):
    """Hourly ERA5 weather for every grid node over the scene dates, one cached JSON per node.

    Deployment note: at routing time the same variables come from Open-Meteo's *forecast*
    endpoint (api.open-meteo.com/v1/forecast) for the query hour; not implemented here.
    """
    import pandas as pd
    src = cfg["features"]["sources"]
    cache = cfg.path("features", "sources", "openmeteo_cache")
    cache.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg.path("data", "dataset_csv"), usecols=["granule"]).drop_duplicates()
    ts = pd.to_datetime(df["granule"].str.extract(r"_(\d{8}T\d{6})_")[0], format="%Y%m%dT%H%M%S")
    # one extra day each side: local days straddle two UTC dates
    start = (ts.min() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end = (ts.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    lats, lons = openmeteo_grid(cfg)
    for la in lats:
        for lo in lons:
            f = cache / f"{la:.2f}_{lo:.2f}_{start}_{end}.json"
            if f.exists():
                continue
            r = requests.get(src["openmeteo_url"], timeout=120, params={
                "latitude": la, "longitude": lo, "start_date": start, "end_date": end,
                "hourly": ",".join(OPENMETEO_VARS), "timezone": "GMT"})
            r.raise_for_status()
            f.write_text(r.text)
            log.info("  open-meteo %.2f, %.2f cached", la, lo)
            time.sleep(1.0)   # stay far below the free tier's rate limit
    log.info("open-meteo: %d nodes, %s to %s -> %s", len(lats) * len(lons), start, end, cache)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["lariac", "buildings", "openmeteo"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.what == "lariac":
        fetch_lariac(cfg, args.workers)
    elif args.what == "buildings":
        fetch_buildings(cfg)
    else:
        fetch_openmeteo(cfg)


if __name__ == "__main__":
    main()
