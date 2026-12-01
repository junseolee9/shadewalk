"""Observed-vs-predicted validation and the venue exposure / priority study.

Unit tests for the scoring helpers, plus one end-to-end run of both scripts on the
synthetic world of test_pipeline (granules, NLCD rasters, a trained model, cached routes).
"""
import json
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import observed_vs_predicted as OVP
from scripts import venue_exposure as VE
from scripts import venues as V
from shadewalk.config import BBox
from shadewalk.routing import Route

from test_pipeline import PARK, project  # noqa: F401  (fixture)


# ------------------------------------------------------------------ compare / pooled

def test_compare_counts_a_near_tie_as_similar_but_not_top1():
    obs = [0.50, 0.10, 0.15]            # satellite: R2 coolest, R3 almost as cool
    pred = [0.40, 0.20, 0.05]           # model: picks R3
    out = OVP.compare(obs, pred, [1000, 1100, 1150], tol_c=0.1)
    assert not out["top1_agree"]
    assert out["near_agree"]            # 0.05 degC worse than the best is "similarly cool"
    assert out["pick_obs_rank"] == 2
    assert out["len_diff_pct"] == pytest.approx(100 * (1150 / 1100 - 1), abs=0.01)
    assert out["obs_gain_vs_shortest_model_c"] == pytest.approx(0.35)
    assert out["chance_top1"] == pytest.approx(1 / 3, abs=1e-3)
    assert not OVP.compare(obs, pred, [1000, 1100, 1150], tol_c=0.01)["near_agree"]


def test_compare_identical_picks_overlap_fully():
    out = OVP.compare([0.3, 0.1], [0.2, 0.0], [1000, 1200])
    assert out["top1_agree"] and out["near_agree"]
    assert out["pick_overlap"] == 1.0 and out["pick_obs_rank"] == 1
    assert np.isnan(out["corr_pearson"])          # undefined with two candidates


def test_compare_overlap_between_different_picks():
    a = Route("R1", [(-118.30, 34.00), (-118.29, 34.00)], 900, "x")
    b = Route("R2", [(-118.30, 34.00), (-118.295, 34.00), (-118.295, 34.004),
                     (-118.29, 34.004)], 1300, "x")
    out = OVP.compare([0.2, 0.0], [0.0, 0.2], [900, 1300], routes=[a, b])
    assert not out["top1_agree"]
    assert 0.0 < out["pick_overlap"] < 1.0        # they share the first half of the street


def test_pooled_within_trip_correlation_removes_trip_level_offsets():
    # two trips whose levels differ by 5 degC; within each trip the model orders perfectly
    rows = []
    for pair, base in ((0, 0.0), (1, 5.0)):
        for k, (o, q) in enumerate(((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))):
            rows.append({"granule": "g", "mode": "m", "pair": pair, "route": f"R{k}",
                         "obs_dlst_c": base + o, "pred_dlst_c": -base + q})
    p = OVP.pooled(pd.DataFrame(rows))
    assert p["pooled_pearson"] < 0                # raw levels disagree ...
    assert p["within_trip_pearson"] == pytest.approx(1.0)   # ... the ordering does not


# ------------------------------------------------------------------ exposure helpers

def test_route_metrics_and_unobserved_routes():
    v = np.array([3.0, 3.0, -1.0, np.nan, 1.0])
    m = VE.route_metrics(v, spacing_m=80, min_valid=0.6)
    assert m["valid_share"] == 0.8
    assert m["mean_dlst_c"] == pytest.approx(1.5)
    assert m["hot_share"] == pytest.approx(0.5)
    # positive anomalies 3+3+1 = 7 degC-points x 1 min each, scaled up for 20 % unobserved
    assert m["excess_degmin"] == pytest.approx(7 / 0.8, abs=0.01)
    assert np.isnan(VE.route_metrics([np.nan, np.nan, 1.0], 50)["mean_dlst_c"])


def test_hottest_window_needs_half_observed():
    i, w = VE.hottest_window([0, 0, 5, 6, 0, np.nan, np.nan], window=2)
    assert i == 2 and w == pytest.approx(5.5)     # the all-NaN window is skipped
    i2, _ = VE.hottest_window([np.nan, np.nan, np.nan], window=2)
    assert i2 is None


def test_hottest_window_half_observed_counts():
    i, w = VE.hottest_window([0, 0, np.nan, 9], window=2)
    assert i == 2 and w == 9


def test_classify():
    assert VE.classify(2.5, 0.1) == "shade infrastructure"
    assert VE.classify(2.5, 0.8) == "cool-route wayfinding + shade"
    assert VE.classify(-1.0, 2.0) == "lower priority"
    assert VE.classify(np.nan, 0.0) == "no data"


def test_trip_summary_respects_the_cap():
    g = pd.DataFrame({"route": ["R1", "R2", "R3"], "distance_m": [1000, 1250, 2000],
                      "mean_dlst_c": [2.0, 1.2, -1.0], "hot_share": [0.5, 0.2, 0.0],
                      "excess_degmin": [20, 10, 0]})
    s = VE.trip_summary(g, cap=1.3)
    assert s["coolest_route"] == "R2" and s["reachable_cooling_c"] == pytest.approx(0.8)
    assert s["uncapped_cooling_c"] == pytest.approx(3.0)
    assert VE.trip_summary(g, cap=None)["coolest_route"] == "R3"


# ------------------------------------------------------------------ venue list / sampling

def test_manual_venues_only_verified_in_box_and_not_duplicates(tmp_path):
    box = BBox(-118.6, 33.9, -117.6, 34.4)
    geocoded = pd.DataFrame([{"venue": "A", "geocoder_label": "a", "lon": -118.30, "lat": 34.00}])
    pd.DataFrame([
        {"venue": "A", "lon": np.nan, "lat": np.nan, "verified": "n/a"},       # already there
        {"venue": "B", "lon": -118.20, "lat": 34.05, "verified": "yes"},       # added
        {"venue": "C", "lon": -118.10, "lat": 34.05, "verified": "no"},        # unverified
        {"venue": "D", "lon": -118.18, "lat": 33.76, "verified": "yes"},       # outside box
        {"venue": "E", "lon": -118.3005, "lat": 34.0005, "verified": "yes"},   # next to A
    ]).to_csv(tmp_path / "v.csv", index=False)
    out = V.merge_manual_venues(geocoded, tmp_path / "v.csv", box)
    assert list(out["venue"]) == ["A", "B"]


def test_shipped_manual_venue_file_parses_and_adds_nothing_unverified():
    m = pd.read_csv(V.MANUAL_VENUES)
    assert {"venue", "lon", "lat", "verified", "status"} <= set(m.columns)
    assert not m["venue"].duplicated().any()
    box = BBox(-118.63025, 33.88064, -117.55804, 34.4018)
    empty = pd.DataFrame(columns=["venue", "geocoder_label", "lon", "lat"])
    added = V.merge_manual_venues(empty, V.MANUAL_VENUES, box)
    verified = m["verified"].astype(str).str.lower().isin(["yes", "true", "1"])
    assert len(added) <= int(verified.sum())


def test_top_up_appends_without_renumbering(monkeypatch):
    calls = []

    def fake_origins(cfg, lc, rng, centre, n, lo, hi):
        calls.append(n)
        return [(centre[0] + 0.01 * (k + 1), centre[1], 5.0) for k in range(n)]

    monkeypatch.setattr(V, "sample_origins", fake_origins)
    venues = pd.DataFrame([{"venue": "A", "lon": -118.3, "lat": 34.0},
                           {"venue": "B", "lon": -118.2, "lat": 34.1}])
    pairs = pd.DataFrame([{"pair": i, "kind": "sampled-origin", "venue": "A",
                           "start_lon": 0, "start_lat": 0, "end_lon": 0, "end_lat": 0,
                           "straight_km": 1, "mean_canopy_100m": 1} for i in range(4)])
    cfg = {"preprocess": {"random_seed": 461}}
    out = V.top_up_pairs(cfg, None, pairs, venues, min_trips=3)
    assert calls == [3]                                      # A already has 4, B has 0
    assert list(out["pair"]) == list(range(7))
    assert (out.iloc[:4] == pairs).all().all()               # old rows untouched
    assert set(out.iloc[4:]["kind"]) == {"top-up"} and set(out.iloc[4:]["venue"]) == {"B"}


# ------------------------------------------------------------------ end to end

def _write_venue_trips(root, n=3):
    """Cached venue trips in the synthetic world: a hot straight route and a park detour."""
    processed = root / "processed"
    cache = root / "cache" / "routes" / "freeroute" / "venues"
    cache.mkdir(parents=True)
    rows = []
    for k in range(n):
        y1, y2 = 34.050 - 0.004 * k, 34.020 - 0.004 * k
        x = PARK[0] + 0.012
        hot = [[x, y1], [x, y2]]
        cool = [[x, y1], [PARK[0], y1], [PARK[0], y2], [x, y2]]
        routes = [{"name": "R1", "coords": hot, "distance_m": 3340.0, "source": "t"},
                  {"name": "R2", "coords": cool, "distance_m": 4100.0, "source": "t"}]
        (cache / f"pair_{k:04d}.json").write_text(json.dumps({"routes": routes}))
        rows.append({"pair": k, "kind": "near-venue" if k else "sampled-origin",
                     "venue": "Test Arena", "start_lon": x, "start_lat": y1,
                     "end_lon": x, "end_lat": y2, "straight_km": 3.3, "mean_canopy_100m": 10.0})
    pd.DataFrame(rows).to_csv(processed / "venue_pairs_freeroute.csv", index=False)


def test_scripts_end_to_end(project, tmp_path, monkeypatch):  # noqa: F811
    from shadewalk import model
    from shadewalk.dataset import build_dataset

    root = tmp_path / "data"
    (root / "processed").mkdir(parents=True)
    project["data"]["dataset_csv"] = str(root / "processed" / "train.csv")
    project["model"]["target"] = "dlst"
    project["preprocess"]["robust_z"] = float("inf")       # keep the synthetic park
    for d in ("tables", "figures"):
        (tmp_path / d).mkdir(exist_ok=True)
    cfg_path = tmp_path / "config2.yaml"
    cfg_path.write_text(yaml.safe_dump(dict(project)))

    df = build_dataset(project)
    df.to_csv(project["data"]["dataset_csv"], index=False)
    rf, metrics = model.train(df, project)
    model.save(rf, metrics, project)
    _write_venue_trips(root)

    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path), "--modes", "venues"])
    OVP.main()
    tables = tmp_path / "tables"
    ev = pd.read_csv(tables / "observed_vs_predicted.csv")
    assert len(ev) > 0 and set(ev["mode"]) == {"venues"} and set(ev["month"]) == {7}
    assert ev["top1_agree"].mean() > 0.8            # both see the park as cooler
    assert (ev["len_obs_m"] == 4100).mean() > 0.8
    s = pd.read_csv(tables / "observed_vs_predicted_summary.csv", index_col=0)
    assert {"near_agreement_pct", "within_trip_pearson", "pooled_pearson"} <= set(s.columns)
    assert (tables / "observed_vs_predicted_routes.csv").exists()

    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path), "--months", "7",
                                      "--cap", "1.3", "--hot", "-50"])
    VE.main()
    tr = pd.read_csv(tables / "venue_trip_exposure.csv")
    assert len(tr) == 3
    assert (tr["coolest_route"] == "R2").all()      # the park detour is within 1.3x
    assert (tr["reachable_cooling_c"] > 0.5).all()
    pri = pd.read_csv(tables / "venue_priority.csv")
    assert pri.loc[0, "priority_class"] == "cool-route wayfinding + shade"
    assert bool(pri.loc[0, "low_sample"])           # three trips: no per-venue claim
    samp = pd.read_csv(tables / "venue_sampling.csv")
    assert samp.loc[0, "near_venue"] == 2 and samp.loc[0, "sampled_origin"] == 1
    assert len(pd.read_csv(tables / "venue_hotspots.csv")) >= 1
    assert (tmp_path / "figures" / "venue_priority.png").exists()

    from scripts.make_figures import fig_venue_multiobjective
    fig_venue_multiobjective(tables, tmp_path / "figures")
    assert (tmp_path / "figures" / "venue_multiobjective.png").exists()
