"""Heat-penalised graph search on a synthetic street grid (no network, no rasters)."""
import numpy as np

from shadewalk.graph_routing import WalkGraph, default_lams, heat_sweep, trip_bbox

N = 7                 # 7 x 7 grid of intersections
STEP = 0.001          # ~100 m blocks
LON0, LAT0 = -118.30, 34.00


def grid_overpass(n=N):
    """Overpass-shaped JSON for an n x n street grid."""
    nid = lambda i, j: 1000 + i * n + j  # noqa: E731
    els = [{"type": "node", "id": nid(i, j), "lon": LON0 + j * STEP, "lat": LAT0 + i * STEP}
           for i in range(n) for j in range(n)]
    w = 1
    for i in range(n):               # east-west streets
        els.append({"type": "way", "id": w, "nodes": [nid(i, j) for j in range(n)]})
        w += 1
    for j in range(n):               # north-south streets
        els.append({"type": "way", "id": w, "nodes": [nid(i, j) for i in range(n)]})
        w += 1
    return {"elements": els}


def node_at(g, i, j):
    return int(np.argmin(np.hypot(g.lon - (LON0 + j * STEP), g.lat - (LAT0 + i * STEP))))


def hot_row_graph(hot_rows=(0, 1, 2), hot=5.0, cool=-2.0):
    """Grid whose southern rows are hot and whose top row is cool."""
    g = WalkGraph.from_overpass(grid_overpass())
    lon, lat, e = g.edge_sample_points(30.0)
    row = np.round((lat - LAT0) / STEP).astype(int)
    vals = np.where(np.isin(row, hot_rows), hot, 0.0)
    vals = np.where(row >= N - 1, cool, vals)
    g.set_heat_from_points(vals, e)
    return g


def test_grid_is_built_undirected_without_duplicates():
    g = WalkGraph.from_overpass(grid_overpass())
    assert len(g.lon) == N * N
    assert len(g.u) == 2 * N * (N - 1)
    assert np.all(g.length_m > 90) and np.all(g.length_m < 120)


def test_lambda_zero_is_shortest_and_large_lambda_avoids_heat():
    # only the southern street is hot: one block north is a cooler parallel street
    g = hot_row_graph(hot_rows=(0,), cool=0.0)
    src, dst = node_at(g, 0, 0), node_at(g, 0, N - 1)     # along the hot southern edge
    paths = heat_sweep(g, src, dst, default_lams())
    short, coolest = paths[0], min(paths, key=lambda p: p.mean_heat_c)
    assert short.lam == 0.0
    assert abs(short.length_m - (N - 1) * 92.2) < 30       # straight along row 0
    assert coolest.mean_heat_c < short.mean_heat_c - 3     # escapes the hot rows
    assert coolest.length_m > short.length_m
    # the sweep returns distinct paths, ordered from short/hot to long/cool
    assert len({tuple(p.nodes) for p in paths}) == len(paths)
    assert paths[-1].length_m >= paths[0].length_m


def test_uniform_heat_gives_a_single_path():
    g = hot_row_graph(hot_rows=(), cool=0.0)
    paths = heat_sweep(g, node_at(g, 0, 0), node_at(g, 3, 3), default_lams())
    assert len(paths) == 1


def test_unobserved_edges_get_the_median_and_are_reported():
    g = WalkGraph.from_overpass(grid_overpass())
    lon, lat, e = g.edge_sample_points(30.0)
    vals = np.where(e % 2 == 0, 1.0, np.nan)
    share = g.set_heat_from_points(vals, e)
    assert 0.4 < share < 0.6
    assert np.all(np.isfinite(g.heat)) and np.allclose(g.heat, 1.0)


def test_trip_bbox_contains_both_ends_with_padding():
    s, w, n, e = trip_bbox((-118.30, 34.00), (-118.28, 34.01))
    assert s < 34.00 and n > 34.01 and w < -118.30 and e > -118.28
    assert (n - 34.01) * 111_320 >= 599


def test_cut_loops_removes_out_and_back():
    from shadewalk.graph_routing import _cut_loops
    assert _cut_loops([1, 2, 3, 4, 3, 2, 5]) == [1, 2, 5]
    assert _cut_loops([1, 2, 3]) == [1, 2, 3]


def test_coolest_paths_finds_a_long_cool_detour():
    """Hot direct street, a cool street three blocks north: the cooler route is longer.

    A cooler *mean* here needs extra length through cool streets, which the penalised
    sweep alone cannot buy (cool edges can only become nearly free, not rewarding)."""
    from shadewalk.graph_routing import coolest_paths
    g = WalkGraph.from_overpass(grid_overpass())
    lon, lat, e = g.edge_sample_points(30.0)
    row = np.round((lat - LAT0) / STEP).astype(int)
    vals = np.where(row <= 1, 3.0, np.where(row >= 3, -3.0, 0.0))
    g.set_heat_from_points(vals, e)
    src, dst = node_at(g, 0, 1), node_at(g, 0, N - 2)
    paths = coolest_paths(g, src, dst)
    short = paths[0]
    best = min(paths, key=lambda p: p.mean_heat_c)
    assert best.mean_heat_c < short.mean_heat_c - 2.0
    assert best.length_m > 1.5 * short.length_m
    # no returned path walks the same node twice
    assert all(len(set(p.nodes)) == len(p.nodes) for p in paths)
