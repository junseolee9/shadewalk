"""decide(): filters are optional and off by default; the legacy settings still work."""
from shadewalk.config import load_config
from shadewalk.scoring import RouteStats, decide, scoring_settings

W = {"heat": 0.4, "no_shade": 0.3, "distance": 0.3}


def routes():
    # shortest and hot; slightly cooler at +10 %; much cooler but 1.6x long
    return [RouteStats("short", 1000, 40.0, 45.0, 5.0),
            RouteStats("near", 1100, 39.6, 44.0, 8.0),
            RouteStats("far", 1600, 37.0, 40.0, 30.0)]


def test_no_filters_by_default():
    d = decide(routes(), {"heat": 1.0, "no_shade": 0.0, "distance": 0.0})
    assert d.chosen.name == "far"                       # nothing removed, heat alone decides
    assert all(s.eligible for s in d.ranked)


def test_small_cooling_is_kept_without_the_threshold():
    rs = routes()[:2]                                   # only 0.4 degC on offer
    assert decide(rs, {"heat": 1.0, "no_shade": 0.0, "distance": 0.0}).chosen.name == "near"
    assert decide(routes()[:2], {"heat": 1.0, "no_shade": 0.0, "distance": 0.0},
                  min_cooling_c=1.0).chosen.name == "short"


def test_legacy_filters_reproduce_old_behaviour():
    d = decide(routes(), W, max_detour=1.3, min_cooling_c=1.0)
    assert not [s for s in d.ranked if s.name == "far"][0].eligible
    assert d.chosen.name == "short"                     # 0.4 degC < 1 degC rule


def test_distance_weight_still_trades_off():
    d = decide(routes(), {"heat": 0.0, "no_shade": 0.0, "distance": 1.0})
    assert d.chosen.name == "short"


def test_config_defaults_unfiltered_and_legacy_block_present():
    cfg = load_config()
    sc = scoring_settings(cfg)
    assert sc["max_detour"] is None and sc["min_cooling_c"] is None
    old = scoring_settings(cfg, filtered=True)
    assert old["max_detour"] == 1.3 and old["min_cooling_c"] == 1.0
    assert old["weights"] == sc["weights"]


SCALES = {"heat_c": 1.0, "shade_pp": 10.0, "detour": 1.0}


def test_fixed_scale_is_an_exchange_rate():
    # "near": 0.4 degC for +10 %; "far": 3 degC for +60 %
    heat_led = decide(routes(), {"heat": 0.5, "no_shade": 0.0, "distance": 0.5},
                      normalization="fixed", scales=SCALES)
    assert heat_led.chosen.name == "far"        # 3 degC beats 0.6 detour units at 1:1
    dist_led = decide(routes(), {"heat": 0.1, "no_shade": 0.0, "distance": 0.9},
                      normalization="fixed", scales=SCALES)
    assert dist_led.chosen.name == "short"      # 0.1*3 < 0.9*0.6 and 0.1*0.4 < 0.9*0.1
    assert dist_led.shortest.score == 0.0


def test_fixed_scale_ignores_tiny_spreads_that_per_trip_inflates():
    tiny = [RouteStats("short", 1000, 40.00, 45.0, 5.0), RouteStats("alt", 1150, 39.95, 45.0, 5.0)]
    w = {"heat": 0.6, "no_shade": 0.0, "distance": 0.4}
    assert decide([*map(_cp, tiny)], w).chosen.name == "alt"                 # 0.05 degC -> full scale
    assert decide([*map(_cp, tiny)], w, normalization="fixed",
                  scales=SCALES).chosen.name == "short"                   # 0.05 degC is worth little


def test_config_uses_fixed_scales_and_legacy_keeps_per_trip():
    cfg = load_config()
    assert scoring_settings(cfg)["normalization"] == "fixed"
    assert set(scoring_settings(cfg)["scales"]) == {"heat_c", "shade_pp", "detour"}
    assert scoring_settings(cfg, filtered=True)["normalization"] == "per_trip"


def _cp(s):
    from dataclasses import replace
    return replace(s)
