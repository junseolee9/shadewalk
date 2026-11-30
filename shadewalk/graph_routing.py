"""Coolest-possible walking route by searching the OSM pedestrian graph directly.

The ORS-based candidates in `routing.py` are a *sample* of the corridor: they can miss a
cooler route whose shape no offset waypoint happens to produce. This module removes that
limit for evaluation. It downloads the walkable OSM network around one trip, attaches an
observed temperature to every edge, and sweeps a heat penalty

    cost(e) = length(e) * max(eps, 1 + lam * (heat(e) - heat_ref))

from lam = 0 (the shortest path) upward, where heat_ref is the mean heat of that shortest
path. Streets cooler than the shortest route get cheaper as lam grows (down to eps of
their length), hotter ones get more expensive, so large lam buys long detours through cool
streets. Each lam gives one path; every distinct path is kept and judged by its actual
length-weighted mean heat, which is what the routes are compared on.

Why not penalise heat above the graph minimum, length * (1 + lam * (heat - heat_min))?
That minimises *total* exposure, length x heat, so any extra length costs more than the
cooling it buys and long cool detours are never found. Mean heat is a ratio and cannot be
minimised by one shortest-path call; the reference-shifted sweep is a practical way to
enumerate the candidates that trade length for a lower mean.

This is a sweep, not an exact optimisation: a route with a lower mean than every path it
returns can in principle exist. In tests it finds the cool parallel street that the
sampled ORS candidates miss; treat "coolest possible" as the coolest found.

Only `requests`, `numpy` and `scipy` are used: the graph is a sparse matrix and the search
is `scipy.sparse.csgraph.dijkstra`.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .routing import haversine

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# Ways a pedestrian cannot use. Everything else tagged highway=* is kept.
_EXCLUDED_HIGHWAY = ("motorway|motorway_link|trunk|trunk_link|construction|proposed|"
                     "raceway|bus_guideway|escape|busway")


def overpass_query(south, west, north, east) -> str:
    return (f'[out:json][timeout:120];'
            f'way["highway"]["highway"!~"^({_EXCLUDED_HIGHWAY})$"]'
            f'["foot"!~"^(no|private)$"]["access"!~"^(no|private)$"]'
            f'({south:.6f},{west:.6f},{north:.6f},{east:.6f});'
            f'(._;>;);out body;')


def fetch_osm(bbox: tuple[float, float, float, float], cache_dir: Path,
              url: str = OVERPASS_URL, sleep_s: float = 2.0, retries: int = 6) -> dict:
    """Overpass JSON for the walkable ways in (south, west, north, east), cached on disk."""
    q = overpass_query(*bbox)
    key = hashlib.sha1(q.encode()).hexdigest()[:16]
    f = cache_dir / f"osm_{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    cache_dir.mkdir(parents=True, exist_ok=True)
    delay = 10.0
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, data={"data": q}, timeout=180,
                              headers={"User-Agent": "shadewalk-research/0.1"})
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 200:
            break
        if r.status_code not in (429, 502, 503, 504) or attempt == retries:
            r.raise_for_status()
        time.sleep(delay)
        delay *= 2
    d = r.json()
    f.write_text(json.dumps(d))
    time.sleep(sleep_s)
    return d


@dataclass
class WalkGraph:
    """Undirected walk graph: node coordinates plus one record per node-to-node segment."""
    lon: np.ndarray            # (n_nodes,)
    lat: np.ndarray
    u: np.ndarray              # (n_edges,) node indices
    v: np.ndarray
    length_m: np.ndarray       # (n_edges,)
    heat: np.ndarray = field(default=None)   # (n_edges,) degC anomaly, NaN = unobserved

    @classmethod
    def from_overpass(cls, d: dict) -> "WalkGraph":
        nodes = {e["id"]: (e["lon"], e["lat"]) for e in d["elements"] if e["type"] == "node"}
        ids = sorted(nodes)
        idx = {nid: i for i, nid in enumerate(ids)}
        seen, us, vs = set(), [], []
        for e in d["elements"]:
            if e["type"] != "way":
                continue
            nd = [n for n in e.get("nodes", []) if n in idx]
            for a, b in zip(nd[:-1], nd[1:]):
                i, j = idx[a], idx[b]
                k = (min(i, j), max(i, j))
                if i == j or k in seen:
                    continue
                seen.add(k)
                us.append(k[0])
                vs.append(k[1])
        lon = np.array([nodes[n][0] for n in ids])
        lat = np.array([nodes[n][1] for n in ids])
        u, v = np.array(us, dtype=int), np.array(vs, dtype=int)
        length = haversine(lon[u], lat[u], lon[v], lat[v]) if len(u) else np.zeros(0)
        return cls(lon, lat, u, v, np.maximum(length, 0.01))

    def edge_sample_points(self, spacing_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points along every edge: (lon, lat, edge index). At least the midpoint per edge."""
        n = np.maximum(1, np.ceil(self.length_m / spacing_m).astype(int))
        e = np.repeat(np.arange(len(self.u)), n)
        # fractions (k + 0.5) / n for k = 0..n-1, i.e. centres of n equal pieces
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        t = (k + 0.5) / n[e]
        lon = self.lon[self.u[e]] + t * (self.lon[self.v[e]] - self.lon[self.u[e]])
        lat = self.lat[self.u[e]] + t * (self.lat[self.v[e]] - self.lat[self.u[e]])
        return lon, lat, e

    def set_heat_from_points(self, values: np.ndarray, edge_idx: np.ndarray) -> float:
        """Edge heat = mean of its sample values. Unobserved edges get the graph median.

        Returns the share of total edge length that had no observation at all."""
        s = np.bincount(edge_idx, weights=np.where(np.isfinite(values), values, 0),
                        minlength=len(self.u))
        c = np.bincount(edge_idx, weights=np.isfinite(values).astype(float),
                        minlength=len(self.u))
        heat = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        missing = ~np.isfinite(heat)
        fill = np.nanmedian(heat) if (~missing).any() else 0.0
        self.heat = np.where(missing, fill, heat)
        return float(self.length_m[missing].sum() / max(self.length_m.sum(), 1e-9))

    def nearest_node(self, lon: float, lat: float) -> tuple[int, float]:
        d = haversine(lon, lat, self.lon, self.lat)
        i = int(np.argmin(d))
        return i, float(d[i])

    def largest_component_mask(self) -> np.ndarray:
        from scipy.sparse.csgraph import connected_components
        n = len(self.lon)
        m = csr_matrix((np.ones(len(self.u)), (self.u, self.v)), shape=(n, n))
        _, lab = connected_components(m, directed=False)
        return lab == np.bincount(lab).argmax()


@dataclass
class GraphPath:
    lam: float
    nodes: list[int]
    length_m: float
    mean_heat_c: float          # length-weighted mean edge heat
    coords: list[tuple[float, float]]


def _path_nodes(pred: np.ndarray, src: int, dst: int) -> list[int]:
    out, n = [], dst
    while n != src:
        if n < 0:
            return []
        out.append(n)
        n = pred[n]
    out.append(src)
    return out[::-1]


def heat_sweep(g: WalkGraph, src: int, dst: int, lams, eps: float = 0.05,
               max_rounds: int = 4, tol_c: float = 0.02) -> list[GraphPath]:
    """Optimal path under each heat penalty; duplicates (same node sequence) collapsed.

    Round 1 uses heat_ref = the shortest path's mean heat. Each later round lowers heat_ref
    to the coolest mean found so far and sweeps lam again (a Dinkelbach-style step for the
    mean-heat ratio), stopping once the coolest mean improves by less than `tol_c`.
    `lams` must start with 0, which gives the shortest path."""
    if lams[0] != 0:
        raise ValueError("the first lam must be 0 (the shortest path)")
    if g.heat is None:
        raise ValueError("set edge heat first")
    n = len(g.lon)
    key = {}
    for k, (a, b) in enumerate(zip(g.u, g.v)):
        key[(a, b)] = k
        key[(b, a)] = k
    U, V = np.r_[g.u, g.v], np.r_[g.v, g.u]
    out, seen = [], set()

    def solve(w, lam):
        m = csr_matrix((np.r_[w, w], (U, V)), shape=(n, n))
        _, pred = dijkstra(m, directed=True, indices=src, return_predecessors=True)
        nodes = _path_nodes(pred, src, dst)
        if not nodes or tuple(nodes) in seen:
            return
        seen.add(tuple(nodes))
        es = np.array([key[(a, b)] for a, b in zip(nodes[:-1], nodes[1:])], dtype=int)
        L = float(g.length_m[es].sum())
        H = float((g.length_m[es] * g.heat[es]).sum() / L) if L > 0 else float("nan")
        out.append(GraphPath(float(lam), nodes, L, H,
                             [(float(g.lon[i]), float(g.lat[i])) for i in nodes]))

    solve(g.length_m, 0.0)                            # the shortest path
    if not out:
        return out
    ref = out[0].mean_heat_c
    for _ in range(max_rounds):
        for lam in lams[1:]:
            solve(g.length_m * np.maximum(eps, 1.0 + lam * (g.heat - ref)), lam)
        best = min(p.mean_heat_c for p in out)
        if ref - best < tol_c:
            break
        ref = best
    return out


def _tree_sums(order, pred, eidx_of, length, heat):
    """Length and length x heat along each node's tree path back to the root."""
    L = np.zeros(len(pred))
    LH = np.zeros(len(pred))
    for m in order:                                   # parents come before children
        p = pred[m]
        if p < 0:
            continue
        k = eidx_of(p, m)
        L[m] = L[p] + length[k]
        LH[m] = LH[p] + length[k] * heat[k]
    return L, LH


def via_node_paths(g: WalkGraph, src: int, dst: int, lams, detour_grid,
                   eps: float = 0.05, top_k: int = 3) -> list[GraphPath]:
    """Coolest-on-average route through any single via node, per detour limit.

    For each penalty lam, one Dijkstra tree from the start and one from the destination
    give, for every node m, the route start -> m -> destination. Its length and mean heat
    follow from sums along the two trees, so all n via-node routes are scored at once.
    For each limit in `detour_grid` (multiples of the shortest length) the `top_k` via
    routes with the lowest mean heat under that limit are rebuilt, any loops (where the
    two halves overlap) are cut, and they are re-scored. U-turn via nodes are skipped. This finds routes that lower the mean by
    adding cool distance, which a single penalised shortest path cannot.
    """
    n = len(g.lon)
    key = {}
    for k, (a, b) in enumerate(zip(g.u.tolist(), g.v.tolist())):
        key[(a, b)] = k
        key[(b, a)] = k
    eidx_of = lambda a, b: key[(int(a), int(b))]  # noqa: E731
    U, V = np.r_[g.u, g.v], np.r_[g.v, g.u]

    w0 = csr_matrix((np.r_[g.length_m, g.length_m], (U, V)), shape=(n, n))
    d0, _ = dijkstra(w0, directed=True, indices=src, return_predecessors=True)
    L_short = d0[dst]
    if not np.isfinite(L_short):
        return []
    # mean heat of the shortest path sets the penalty reference
    sp = heat_sweep(g, src, dst, [0.0], eps=eps)
    ref = sp[0].mean_heat_c if sp else float(np.median(g.heat))

    out, seen = [], set()
    for lam in lams:
        w = g.length_m * np.maximum(eps, 1.0 + lam * (g.heat - ref))
        m = csr_matrix((np.r_[w, w], (U, V)), shape=(n, n))
        ds, ps = dijkstra(m, directed=True, indices=src, return_predecessors=True)
        dt, pt = dijkstra(m, directed=True, indices=dst, return_predecessors=True)
        reach = np.isfinite(ds) & np.isfinite(dt)
        Ls, LHs = _tree_sums(np.argsort(ds), ps, eidx_of, g.length_m, g.heat)
        Lt, LHt = _tree_sums(np.argsort(dt), pt, eidx_of, g.length_m, g.heat)
        Ltot = np.where(reach, Ls + Lt, np.inf)
        # A via node reached and left along the same edge is a U-turn: the route walks into
        # a (cool) dead end and back, counting it twice. Cutting that loop returns the
        # route it branched from, so such nodes would only crowd out real alternatives.
        uturn = (ps == pt) & (np.arange(n) != src) & (np.arange(n) != dst)
        mean = np.where(reach & ~uturn & (Ltot > 0), (LHs + LHt) / np.maximum(Ltot, 1e-9), np.inf)
        for cap in detour_grid:
            cand = np.where(Ltot <= cap * L_short + 1e-6, mean, np.inf)
            k = min(top_k, int(np.isfinite(cand).sum()))
            if k == 0:
                continue
            for v in np.argpartition(cand, k - 1)[:k]:
                nodes = _path_nodes(ps, src, int(v)) + _path_nodes(pt, dst, int(v))[::-1][1:]
                nodes = _cut_loops(nodes)
                if len(nodes) < 2 or tuple(nodes) in seen:
                    continue
                seen.add(tuple(nodes))
                es = np.array([eidx_of(a, b) for a, b in zip(nodes[:-1], nodes[1:])], dtype=int)
                Lp = float(g.length_m[es].sum())
                Hp = float((g.length_m[es] * g.heat[es]).sum() / Lp)
                out.append(GraphPath(float(lam), nodes, Lp, Hp,
                                     [(float(g.lon[i]), float(g.lat[i])) for i in nodes]))
    return out


def _cut_loops(nodes: list[int]) -> list[int]:
    """Remove any cycle: when a node repeats, drop everything between its two visits."""
    out, pos = [], {}
    for x in nodes:
        if x in pos:
            k = pos[x]
            for y in out[k + 1:]:
                pos.pop(y, None)
            out = out[:k + 1]
        else:
            pos[x] = len(out)
            out.append(x)
    return out


def coolest_paths(g: WalkGraph, src: int, dst: int, lams=None,
                  detour_grid=None, eps: float = 0.05) -> list[GraphPath]:
    """Penalised-sweep paths plus via-node paths, de-duplicated; shortest path first."""
    lams = default_lams() if lams is None else lams
    detour_grid = (np.round(np.arange(1.05, 3.001, 0.05), 2) if detour_grid is None
                   else detour_grid)
    paths = heat_sweep(g, src, dst, lams, eps=eps)
    if not paths:
        return paths
    seen = {tuple(p.nodes) for p in paths}
    via_lams = np.r_[0.0, np.geomspace(0.05, 20.0, 8)]
    for p in via_node_paths(g, src, dst, via_lams, detour_grid, eps=eps):
        if tuple(p.nodes) not in seen:
            seen.add(tuple(p.nodes))
            paths.append(p)
    return paths


def default_lams() -> np.ndarray:
    return np.r_[0.0, np.geomspace(0.01, 20.0, 40)]          # per degC


def trip_bbox(start, end, pad_frac: float = 0.6, min_pad_m: float = 600.0):
    """(south, west, north, east) around a trip, padded so detours have room."""
    d = float(haversine(start[0], start[1], end[0], end[1]))
    pad = max(min_pad_m, pad_frac * d)
    lat0 = 0.5 * (start[1] + end[1])
    dlat = pad / 111_320.0
    dlon = pad / (111_320.0 * math.cos(math.radians(lat0)))
    return (min(start[1], end[1]) - dlat, min(start[0], end[0]) - dlon,
            max(start[1], end[1]) + dlat, max(start[0], end[0]) + dlon)
