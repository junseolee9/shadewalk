"""Extra feature groups for the dLST model, each switchable from `features.groups`.

Leakage rule: every column here is a function of (lon, lat, overpass time) plus static
rasters or weather reanalysis. Nothing reads ECOSTRESS LST or any statistic of a scene's
LST, so each column can be computed at routing time for a point and an hour.

    base       config `features.columns` (the shipped six)
    airtemp    ERA5 air temperature / radiation / humidity / wind at the overpass (Open-Meteo)
    canopy_hr  LA County 2024 1 m tree canopy, % within 35 / 75 / 150 m
    landcover  LA County 2017 1 m land-cover class fractions within 75 m
    buildings  LA County 2020 building outlines within 100 m: cover, mean height, count
    solar      sun elevation and azimuth at the pixel and overpass time (pvlib)

The LA County layers cover LA County only; points outside it (parts of the box fall in
Orange and San Bernardino counties) get NaN, never 0. The random forest handles NaN
natively; the linear models impute (see shadewalk.model.model_factories).
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from .config import Config
from .landcover import RasterSampler

log = logging.getLogger(__name__)

GROUP_COLUMNS = {
    "airtemp": ["air_temp_c", "air_temp_max_c", "shortwave_rad", "rel_humidity", "wind_speed"],
    "canopy_hr": ["canopy_hr_35m", "canopy_hr_75m", "canopy_hr_150m"],
    "landcover": ["frac_roads", "frac_buildings", "frac_other_paved", "frac_grass_shrub", "frac_bare"],
    "buildings": ["bld_cover_100m", "bld_height_100m", "bld_count_100m"],
    "solar": ["solar_elevation_deg", "solar_azimuth_deg"],
    # Interactions of within-scene features with day-level weather. Raw weather is nearly
    # constant inside a scene, so the forest used it as a day ID; a product varies pixel by
    # pixel and can express "canopy cools more on hot / sunny days" instead.
    "airtemp_x": ["canopy_x_airtemp", "impervious_x_airtemp", "canopy_x_shortwave", "impervious_x_shortwave"],
    # Sun on the slope at the overpass. Sun position alone is one number per scene; combined
    # with each pixel's slope and aspect it varies pixel by pixel (south-facing slopes heat).
    "terrain": ["illum_cos", "illum_excess", "slope_deg", "eastness", "northness", "tpi_500m", "tpi_2km"],
}
GROUPS = ("base", *GROUP_COLUMNS)
LOCATION = ["lat", "lon"]


def columns_for(cfg: Config, groups=None, drop=None) -> list:
    """Model columns for a list of groups (default: `features.groups` in config), minus
    `drop` (default: `features.drop`)."""
    f = cfg.get("features") or {}
    groups = list(groups if groups is not None else (f.get("groups") or ["base"]))
    drop = tuple(drop if drop is not None else (f.get("drop") or ()))
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        raise ValueError(f"Unknown feature group(s) {bad}; expected some of {GROUPS}")
    cols = []
    for g in groups:
        for c in (f["columns"] if g == "base" else GROUP_COLUMNS[g]):
            if c not in cols and c not in drop:
                cols.append(c)
    return cols


def overpass_utc(granule: pd.Series) -> pd.Series:
    """Overpass time from the granule name (ECOSTRESS file timestamps are UTC)."""
    ts = granule.str.extract(r"_(\d{8}T\d{6})_", expand=False)
    return pd.to_datetime(ts, format="%Y%m%dT%H%M%S", utc=True)


def point_time_utc(df: pd.DataFrame) -> pd.Series:
    """The UTC time each row describes: a `time_utc` column when present (routing: a point
    on a route at the hour being scored), else the overpass from the granule name (training)."""
    if "time_utc" in df.columns:
        return pd.Series(pd.to_datetime(df["time_utc"], utc=True), index=df.index)
    return overpass_utc(df["granule"])


# ------------------------------------------------------------------------- solar

def solar(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    import pvlib
    t = pd.DatetimeIndex(point_time_utc(df))
    sp = pvlib.solarposition.spa_python(t, df["lat"].to_numpy(), df["lon"].to_numpy())
    return pd.DataFrame({"solar_elevation_deg": sp["elevation"].to_numpy(),
                         "solar_azimuth_deg": sp["azimuth"].to_numpy()}, index=df.index)


# ----------------------------------------------------------------------- airtemp

# Note: Open-Meteo's hourly shortwave_radiation is the mean over the *preceding* hour, but
# it is interpolated here like an instantaneous value, so shortwave_rad lags the overpass
# by about 30 min. Kept as is so published results stay reproducible; shift the radiation
# timestamps back 30 min if this group is ever recomputed from scratch.
OM_VARS = {"temperature_2m": "air_temp_c", "shortwave_radiation": "shortwave_rad",
           "relative_humidity_2m": "rel_humidity", "wind_speed_10m": "wind_speed"}


def _load_openmeteo(cfg: Config):
    """Cached ERA5 nodes -> (lats, lons, hourly UTC index, {var: array[lat, lon, hour]}).

    The grid is keyed by the node we *asked* for, from the file name; Open-Meteo snaps each
    request to its nearest ERA5 cell, and the requested nodes sit on that 0.25 deg grid.
    Read once per cache folder: the router calls this for every route it scores.
    """
    cache = cfg.path("features", "sources", "openmeteo_cache")
    return _load_openmeteo_dir(str(cache))


@lru_cache(maxsize=4)
def _load_openmeteo_dir(cache_dir: str):
    cache = Path(cache_dir)
    files = sorted(cache.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No Open-Meteo cache in {cache}. Run: python -m scripts.fetch_layers openmeteo")
    # A node can have several cached files (one per date range fetched). Merge them on the
    # timestamp, then put every node on one shared time axis, so values can never be
    # paired with another file's hours.
    parts: dict = {}
    for f in files:
        la, lo = map(float, re.match(r"(-?[\d.]+)_(-?[\d.]+)_", f.name).groups())
        h = json.loads(f.read_text())["hourly"]
        frame = pd.DataFrame({v: h[v] for v in OM_VARS},
                             index=pd.DatetimeIndex(pd.to_datetime(h["time"], utc=True)), dtype=float)
        parts.setdefault((la, lo), []).append(frame)
    nodes = {k: pd.concat(v).groupby(level=0).last().sort_index() for k, v in parts.items()}
    lats = np.array(sorted({k[0] for k in nodes}))
    lons = np.array(sorted({k[1] for k in nodes}))
    times = pd.DatetimeIndex(sorted(set().union(*(n.index for n in nodes.values()))))
    cube = {v: np.full((len(lats), len(lons), len(times)), np.nan) for v in OM_VARS}
    for (la, lo), frame in nodes.items():
        i, j = np.searchsorted(lats, la), np.searchsorted(lons, lo)
        frame = frame.reindex(times)                 # hours this node lacks stay NaN
        for v in OM_VARS:
            cube[v][i, j] = frame[v].to_numpy()
    return lats, lons, times, cube


def airtemp(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Weather at each pixel at its overpass: linear in time between the hourly values,
    bilinear in space between ERA5 nodes. `air_temp_max_c` is the max of the hourly
    temperature over that local calendar day (a forecast would supply the same at query time).
    """
    from scipy.interpolate import RegularGridInterpolator
    lats, lons, times, cube = _load_openmeteo(cfg)
    tz = cfg["timezone"]
    out = pd.DataFrame(index=df.index, columns=GROUP_COLUMNS["airtemp"], dtype=float)
    t_all = point_time_utc(df)
    hours = (times - times[0]) / pd.Timedelta(hours=1)
    local_day = times.tz_convert(tz).normalize()
    routing = "time_utc" in df.columns
    for t, idx in df.groupby(t_all).groups.items():
        if routing and not times[0] <= t <= times[-1]:
            # interpolating outside the cached hours would extrapolate the edge values
            # (training rows keep the original behaviour, so published features reproduce)
            raise ValueError(f"No cached weather for {t} (cache covers {times[0]} to {times[-1]}). "
                             f"Score on a covered date, or fetch the period with scripts.fetch_layers.")
        th = (t - times[0]) / pd.Timedelta(hours=1)
        k = int(np.clip(np.searchsorted(hours, th) - 1, 0, len(hours) - 2))
        w = (th - hours[k]) / (hours[k + 1] - hours[k])
        pts = np.column_stack([df.loc[idx, "lat"], df.loc[idx, "lon"]])
        for v, col in OM_VARS.items():
            field = (1 - w) * cube[v][:, :, k] + w * cube[v][:, :, k + 1]
            out.loc[idx, col] = RegularGridInterpolator((lats, lons), field)(pts)
        day = local_day == t.tz_convert(tz).normalize()
        tmax = cube["temperature_2m"][:, :, day].max(axis=2)
        out.loc[idx, "air_temp_max_c"] = RegularGridInterpolator((lats, lons), tmax)(pts)
    return out


# ---------------------------------------------------- 10 m window rasters (LA County)

def _read(path: Path, nodata_to_nan=True):
    with rasterio.open(path) as ds:
        a = ds.read(1).astype("float32")
        if nodata_to_nan and ds.nodata is not None:
            a[a == ds.nodata] = np.nan
        return a, ds.profile


def _window_mean(a: np.ndarray, cells: int) -> np.ndarray:
    """Mean over a square window, ignoring NaN; NaN where under half the window is valid."""
    valid = np.isfinite(a)
    num = ndimage.uniform_filter(np.where(valid, a, 0).astype("float32"), cells, mode="constant")
    den = ndimage.uniform_filter(valid.astype("float32"), cells, mode="constant")
    return np.where(den >= 0.5, num / np.maximum(den, 1e-6), np.nan).astype("float32")


def _window_sum(a: np.ndarray, cells: int) -> np.ndarray:
    return (ndimage.uniform_filter(a.astype("float32"), cells, mode="constant") * cells * cells).astype("float32")


def _cells(radius_m: float, res: float) -> int:
    """Odd square window whose side is about twice the radius."""
    return max(1, int(round(2 * radius_m / res)) | 1)


def _write(arr, profile, path: Path):
    p = dict(profile, dtype="float32", nodata=np.nan, compress="deflate", tiled=True,
             blockxsize=256, blockysize=256)   # the source's block size may not be valid for tiles
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **p) as ds:
        ds.write(arr.astype("float32"), 1)


def build_window_rasters(cfg: Config) -> dict:
    """Window features for canopy_hr / landcover / buildings as float GeoTIFFs on the 10 m grid.

    Done once over the whole box, so sampling a training pixel and sampling a point on a
    route read exactly the same raster.
    """
    lar = cfg.path("features", "sources", "lariac_dir")
    bld = cfg.path("features", "sources", "buildings_dir")
    out_dir = cfg.path("features", "sources", "lariac_dir").parent / "window_features"
    made = {}

    canopy, prof = _read(lar / "canopy2024.tif")
    res = prof["transform"].a
    for r in (35, 75, 150):
        p = out_dir / f"canopy_hr_{r}m.tif"
        _write(_window_mean(canopy, _cells(r, res)), prof, p)
        made[f"canopy_hr_{r}m"] = p

    for cls in ("roads", "buildings", "other_paved", "grass_shrub", "bare"):
        a, _ = _read(lar / f"lc_{cls}.tif")
        p = out_dir / f"frac_{cls}.tif"
        _write(_window_mean(a / 100.0, _cells(75, res)), prof, p)
        made[f"frac_{cls}"] = p

    # buildings: window sums of the per-cell counts/areas, masked to the county boundary
    # (the building outlines are countywide, National Forest included)
    county = _read(lar / "county.tif", False)[0] > 0
    n = _cells(100, res)
    cover_cells = _window_sum(county.astype("float32"), n)
    area = _window_sum(_read(bld / "bld_area_m2.tif", False)[0], n)
    harea = _window_sum(_read(bld / "bld_area_h_m2.tif", False)[0], n)
    hsum = _window_sum(_read(bld / "bld_height_area.tif", False)[0], n)
    count = _window_sum(_read(bld / "bld_count.tif", False)[0], n)
    inside = cover_cells >= 0.5 * n * n
    feats = {
        # footprint area over the in-county part of the window; centroid binning can push a
        # big footprint past 100 %, hence the clip
        "bld_cover_100m": np.where(inside, np.clip(area / np.maximum(cover_cells * res * res, 1), 0, 1), np.nan),
        "bld_height_100m": np.where(inside & (harea > 0), hsum / np.maximum(harea, 1e-6), np.nan),
        "bld_count_100m": np.where(inside, count, np.nan),
    }
    # a window with no buildings has a defined cover (0) and count (0) but no mean height;
    # treat that height as 0 m so "open ground" is not confused with "unknown"
    feats["bld_height_100m"] = np.where(inside & (harea <= 0), 0.0, feats["bld_height_100m"])
    for k, a in feats.items():
        p = out_dir / f"{k}.tif"
        _write(a, prof, p)
        made[k] = p
    return made


def _sample_rasters(df, paths: dict) -> pd.DataFrame:
    out = {}
    lon, lat = df["lon"].to_numpy(), df["lat"].to_numpy()
    for col, p in paths.items():
        s = RasterSampler(p, valid_max=np.inf, valid_min=-np.inf)   # nodata is NaN in these rasters
        try:
            out[col] = s.sample(lon, lat)
        finally:
            s.close()
    return pd.DataFrame(out, index=df.index)


def _window_paths(cfg, cols):
    d = cfg.path("features", "sources", "lariac_dir").parent / "window_features"
    missing = [c for c in cols if not (d / f"{c}.tif").exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not built. Run: python -m scripts.add_features --build-rasters")
    return {c: d / f"{c}.tif" for c in cols}


def canopy_hr(df, cfg):
    return _sample_rasters(df, _window_paths(cfg, GROUP_COLUMNS["canopy_hr"]))


def landcover(df, cfg):
    return _sample_rasters(df, _window_paths(cfg, GROUP_COLUMNS["landcover"]))


def buildings(df, cfg):
    return _sample_rasters(df, _window_paths(cfg, GROUP_COLUMNS["buildings"]))


def airtemp_x(df, cfg):
    """canopy / impervious (NLCD, 100 m) times overpass air temperature and shortwave
    radiation. Uses the airtemp columns if already present, else computes them."""
    w = df if {"air_temp_c", "shortwave_rad"} <= set(df.columns) else airtemp(df, cfg)
    return pd.DataFrame({
        "canopy_x_airtemp": df["canopy_100m"] * w["air_temp_c"],
        "impervious_x_airtemp": df["impervious_100m"] * w["air_temp_c"],
        "canopy_x_shortwave": df["canopy_100m"] * w["shortwave_rad"],
        "impervious_x_shortwave": df["impervious_100m"] * w["shortwave_rad"],
    }, index=df.index)


TERRAIN_STATIC = ["slope_deg", "aspect_deg", "eastness", "northness", "tpi_500m", "tpi_2km"]


def build_terrain_rasters(cfg: Config) -> dict:
    """Slope, aspect and topographic position from the 70 m ECOSTRESS-height DEM.

    Same 70 m grid as the LST label, so slope is measured at the scale the label sees.
    aspect = compass direction the slope faces (downhill), clockwise from north.
    eastness / northness = sin(slope) * sin / cos(aspect): 0 on flat ground, so flat pixels
    do not get an arbitrary direction. tpi = height above the mean of the surrounding window.
    """
    dem, prof = _read(cfg.path("data", "elevation_tif"))
    res = prof["transform"].a
    dz_drow, dz_dcol = np.gradient(dem, res)
    gx, gy = dz_dcol, -dz_drow                     # east and north components of the uphill gradient
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.degrees(np.arctan2(-gx, -gy)) % 360   # downhill direction = the way the slope faces
    out = {
        "slope_deg": np.degrees(slope),
        "aspect_deg": aspect,
        "eastness": np.sin(slope) * np.sin(np.radians(aspect)),
        "northness": np.sin(slope) * np.cos(np.radians(aspect)),
        "tpi_500m": dem - _window_mean(dem, _cells(250, res)),
        "tpi_2km": dem - _window_mean(dem, _cells(1000, res)),
    }
    d = cfg.path("data", "elevation_tif").parent / "terrain"
    paths = {}
    for k, a in out.items():
        paths[k] = d / f"{k}.tif"
        _write(a.astype("float32"), prof, paths[k])
    return paths


def terrain(df, cfg):
    """Static terrain at each pixel plus the cosine of the sun's incidence angle on the slope
    at the overpass (1 = sun straight onto the slope, <= 0 = slope faces away from the sun):

        cos i = cos Z cos S + sin Z sin S cos(A_sun - A_slope)

    illum_excess = cos i - cos Z, the extra (or missing) sun due to the tilt; 0 on flat ground.
    Cast shadows from neighbouring ridges are not modelled.
    """
    import pvlib
    d = cfg.path("data", "elevation_tif").parent / "terrain"
    dem = cfg.path("data", "elevation_tif")
    files = [d / f"{k}.tif" for k in TERRAIN_STATIC]
    # rebuild when missing or older than the DEM they were derived from
    if not all(f.exists() for f in files) or min(f.stat().st_mtime for f in files) < dem.stat().st_mtime:
        build_terrain_rasters(cfg)
    st = _sample_rasters(df, {k: d / f"{k}.tif" for k in TERRAIN_STATIC})
    t = pd.DatetimeIndex(point_time_utc(df))
    sp = pvlib.solarposition.spa_python(t, df["lat"].to_numpy(), df["lon"].to_numpy())
    z = np.radians(sp["apparent_zenith"].to_numpy())
    az = np.radians(sp["azimuth"].to_numpy())
    s, a = np.radians(st["slope_deg"].to_numpy()), np.radians(st["aspect_deg"].to_numpy())
    cos_i = np.cos(z) * np.cos(s) + np.sin(z) * np.sin(s) * np.cos(az - a)
    out = st.drop(columns="aspect_deg")
    out["illum_cos"] = cos_i
    out["illum_excess"] = cos_i - np.cos(z)
    return out


BUILDERS = {"airtemp": airtemp, "canopy_hr": canopy_hr, "landcover": landcover,
            "buildings": buildings, "solar": solar, "airtemp_x": airtemp_x, "terrain": terrain}


def add_groups(df: pd.DataFrame, cfg: Config, groups=None) -> pd.DataFrame:
    """Return df with every requested group's columns added; rows are never dropped."""
    out = df.copy()
    for g in groups or BUILDERS:
        if g == "base":
            continue
        log.info("  adding %s", g)
        cols = BUILDERS[g](out, cfg)
        for c in GROUP_COLUMNS[g]:
            out[c] = cols[c].to_numpy(dtype=float)
    return out
