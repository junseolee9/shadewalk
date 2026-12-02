"""Routing with the 20-feature model: extra groups computed at query time, averaged over dates."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from shadewalk import feature_groups as fg
from shadewalk import recommend
from shadewalk.config import load_config
from shadewalk.recommend import Recommender, groups_needed
from shadewalk.routing import Route

V2 = ["lat", "lon", "canopy_100m", "impervious_100m", "elevation_m", "hour",
      "bld_cover_100m", "bld_height_100m", "bld_count_100m",
      "canopy_x_airtemp", "impervious_x_airtemp", "canopy_x_shortwave", "impervious_x_shortwave",
      "illum_cos", "illum_excess", "slope_deg", "eastness", "northness", "tpi_500m", "tpi_2km"]
BASE = V2[:6]


class FakeLC:
    samplers = {"canopy_100m": None, "impervious_100m": None, "elevation_m": None, "canopy_pct": None}

    def features(self, lon, lat):
        n = len(lon)
        return {"canopy_100m": np.full(n, 20.0), "impervious_100m": np.full(n, 60.0),
                "elevation_m": np.full(n, 80.0), "canopy_pct": np.full(n, 20.0)}


class SumModel:
    """Prediction = the day-of-month feature the fake builder writes, so averaging is visible."""
    def predict(self, X):
        return X["bld_cover_100m"].to_numpy()


def fake_add_groups(df, cfg, groups):
    out = df.copy()
    day = pd.to_datetime(out["time_utc"]).dt.day.astype(float) if "time_utc" in out else 0.0
    for g in groups:
        for c in fg.GROUP_COLUMNS[g]:
            out[c] = day if c == "bld_cover_100m" else 1.0
    return out


ROUTE = Route("r", [(-118.2851, 34.0224), (-118.2800, 34.0300)], 1000.0, "ors")


def test_groups_needed_for_the_v2_columns():
    assert groups_needed(V2) == ["buildings", "airtemp_x", "terrain"]
    assert groups_needed(BASE) == []


def test_point_time_prefers_time_utc_over_granule():
    df = pd.DataFrame({"granule": ["ECOv002_L2T_LSTE_1_2_11SLT_20260601T200000_0712_01.tif"],
                       "time_utc": [pd.Timestamp("2026-07-04 20:00", tz="UTC")]})
    assert fg.point_time_utc(df).iloc[0] == pd.Timestamp("2026-07-04 20:00", tz="UTC")
    assert fg.point_time_utc(df.drop(columns="time_utc")).iloc[0] == pd.Timestamp("2026-06-01 20:00", tz="UTC")


def test_v2_prediction_is_averaged_over_the_dates(monkeypatch):
    monkeypatch.setattr(recommend.fg, "add_groups", fake_add_groups)
    rec = Recommender(load_config(), SumModel(), None, FakeLC(), features=V2,
                      dates=[date(2026, 7, 2), date(2026, 7, 10)])
    assert rec.time_aware
    s = rec._stats(ROUTE, 13.0, use_model=True)
    assert s.mean_lst_c == pytest.approx(6.0)              # mean of day 2 and day 10
    one = rec._stats(ROUTE, 13.0, use_model=True, dates=[date(2026, 7, 10)])
    assert one.mean_lst_c == pytest.approx(10.0)


def test_v2_without_dates_is_refused(monkeypatch):
    monkeypatch.setattr(recommend.fg, "add_groups", fake_add_groups)
    rec = Recommender(load_config(), SumModel(), None, FakeLC(), features=V2)
    with pytest.raises(ValueError, match="dates"):
        rec._stats(ROUTE, 13.0, use_model=True)


def test_base_model_ignores_dates():
    class Lat:
        def predict(self, X):
            return X["lat"].to_numpy()
    rec = Recommender(load_config(), Lat(), None, FakeLC(), features=BASE, dates=[date(2026, 7, 2)])
    assert not rec.groups and not rec.time_aware
    assert 34.02 < rec._stats(ROUTE, 13.0, use_model=True).mean_lst_c < 34.03


def test_weather_outside_the_cache_is_an_error_for_routing(monkeypatch):
    times = pd.date_range("2026-06-01", periods=48, freq="h", tz="UTC")
    lats, lons = np.array([33.75, 34.25]), np.array([-118.5, -118.0])
    cube = {v: np.full((2, 2, 48), 25.0) for v in fg.OM_VARS}
    monkeypatch.setattr(fg, "_load_openmeteo", lambda cfg: (lats, lons, times, cube))
    cfg = load_config()
    inside = pd.DataFrame({"lat": [34.0], "lon": [-118.3],
                           "time_utc": [pd.Timestamp("2026-06-01 20:00", tz="UTC")]})
    assert fg.airtemp(inside, cfg)["air_temp_c"].iloc[0] == pytest.approx(25.0)
    outside = inside.assign(time_utc=[pd.Timestamp("2026-12-01 20:00", tz="UTC")])
    with pytest.raises(ValueError, match="No cached weather"):
        fg.airtemp(outside, cfg)
