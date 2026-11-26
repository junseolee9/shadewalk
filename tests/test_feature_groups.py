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


def test_solar_keeps_rows_and_uses_no_label(cfg):
    df = pd.DataFrame({
        "granule": ["ECOv002_L2T_LSTE_44841_001_11SLT_20260602T180012_0713_01"] * 3,
        "lat": [34.02, 34.05, np.nan], "lon": [-118.28, -118.24, -118.3]})
    out = add_groups(df, cfg, ["solar"])
    assert len(out) == len(df)
    # 18:00 UTC on 2 June is 11:00 in LA: sun high in the south-east
    assert 55 < out.loc[0, "solar_elevation_deg"] < 75
    assert 90 < out.loc[0, "solar_azimuth_deg"] < 180
