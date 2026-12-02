"""Feature-group toggles: column resolution and the no-rows-dropped guarantee."""
import numpy as np
import pandas as pd
import pytest

from shadewalk.config import load_config
from shadewalk.dataset import features_for
from shadewalk.feature_groups import GROUP_COLUMNS, add_groups, columns_for


@pytest.fixture
def cfg():
    return load_config(None)


def test_base_is_the_shipped_columns(cfg):
    cfg["features"]["groups"] = ["base"]
    cfg["features"]["drop"] = []
    assert features_for(cfg) == cfg["features"]["columns"]


def test_groups_add_and_drop(cfg):
    cols = columns_for(cfg, ["base", "solar", "landcover"], drop=("lat", "lon"))
    assert "lat" not in cols and "lon" not in cols
    assert cols[-len(GROUP_COLUMNS["solar"]) - len(GROUP_COLUMNS["landcover"]):] == (
        GROUP_COLUMNS["solar"] + GROUP_COLUMNS["landcover"])
    with pytest.raises(ValueError):
        columns_for(cfg, ["base", "not_a_group"])


def test_terrain_aspect_convention(cfg, tmp_path):
    """A plane rising to the north faces south (aspect 180) and has northness < 0."""
    import rasterio
    from rasterio.transform import from_origin

    from shadewalk.feature_groups import build_terrain_rasters
    rows = np.arange(50, dtype="float32")[::-1, None]          # row 0 is the north edge = highest
    dem = np.repeat(rows * 7.0, 50, axis=1)                     # 7 m rise per 70 m cell, ~5.7 deg
    p = tmp_path / "dem.tif"
    with rasterio.open(p, "w", driver="GTiff", width=50, height=50, count=1, dtype="float32",
                       crs="EPSG:32611", transform=from_origin(380000, 3770000, 70, 70)) as ds:
        ds.write(dem, 1)
    cfg["data"]["elevation_tif"] = str(p)
    paths = build_terrain_rasters(cfg)
    with rasterio.open(paths["aspect_deg"]) as a, rasterio.open(paths["slope_deg"]) as s, \
            rasterio.open(paths["northness"]) as n:
        assert abs(a.read(1)[25, 25] - 180) < 1
        assert abs(s.read(1)[25, 25] - np.degrees(np.arctan(0.1))) < 0.1
        assert n.read(1)[25, 25] < 0


def test_openmeteo_merges_date_ranges(cfg, tmp_path):
    """Two cached files for one node (different date ranges) merge on the timestamp."""
    import json

    from shadewalk.feature_groups import _load_openmeteo, OM_VARS

    def write(name, times, temp):
        h = {"time": times, **{v: [temp] * len(times) for v in OM_VARS}}
        (tmp_path / name).write_text(json.dumps({"hourly": h}))
    write("34.00_-118.25_2026-06-01_2026-06-01.json", ["2026-06-01T00:00", "2026-06-01T01:00"], 20.0)
    write("34.00_-118.25_2026-09-01_2026-09-01.json", ["2026-09-01T00:00"], 30.0)
    cfg["features"]["sources"]["openmeteo_cache"] = str(tmp_path)
    lats, lons, times, cube = _load_openmeteo(cfg)
    assert len(times) == 3 and times.is_monotonic_increasing
    assert list(cube["temperature_2m"][0, 0]) == [20.0, 20.0, 30.0]


def test_load_table_names_missing_columns(cfg, tmp_path):
    from shadewalk.dataset import load_table
    p = tmp_path / "aug.csv"
    pd.DataFrame({c: [1.0] for c in cfg["features"]["columns"]}).to_csv(p, index=False)
    cfg["features"]["augmented_csv"] = str(p)
    cfg["features"]["groups"] = ["base", "terrain"]
    with pytest.raises(KeyError, match="illum_cos"):
        load_table(cfg)


def test_router_rejects_features_it_cannot_compute(cfg):
    from types import SimpleNamespace

    from shadewalk.recommend import Recommender
    lc = SimpleNamespace(samplers={"canopy_pct": None, "impervious_pct": None, "canopy_100m": None,
                                   "impervious_100m": None, "elevation_m": None})
    # group columns (terrain here) are computed at query time now ...
    rec = Recommender(cfg, (object(), ["lat", "lon", "illum_cos"], "dlst"), router=None, landcover=lc)
    assert rec.groups == ["terrain"] and rec.time_aware
    # ... but a column no group or raster provides is still refused
    with pytest.raises(ValueError, match="not_a_feature"):
        Recommender(cfg, (object(), ["lat", "lon", "not_a_feature"], "dlst"), router=None, landcover=lc)


def test_solar_keeps_rows_and_uses_no_label(cfg):
    df = pd.DataFrame({
        "granule": ["ECOv002_L2T_LSTE_44841_001_11SLT_20260602T180012_0713_01"] * 3,
        "lat": [34.02, 34.05, np.nan], "lon": [-118.28, -118.24, -118.3]})
    out = add_groups(df, cfg, ["solar"])
    assert len(out) == len(df)
    # 18:00 UTC on 2 June is 11:00 in LA: sun high in the south-east
    assert 55 < out.loc[0, "solar_elevation_deg"] < 75
    assert 90 < out.loc[0, "solar_azimuth_deg"] < 180
