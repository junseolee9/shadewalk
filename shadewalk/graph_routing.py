"""Coolest-possible walking route by searching the OSM pedestrian graph directly.

The ORS-based candidates in `routing.py` are a *sample* of the corridor: they can miss a
cooler route whose shape no offset waypoint happens to produce. This module removes that
limit for evaluation. It downloads the walkable OSM network around one trip, attaches an
observed temperature to every edge, and sweeps a heat penalty

    cost(e) = length(e) * (1 + lam * (heat(e) - heat_min))

from lam = 0 (the shortest path) upward. Each lam gives one optimal path; together they
trace the supported points of the length-versus-heat Pareto front, ending at the coolest
route the network allows. "Coolest within a detour cap" is then the coolest of those paths
whose length stays under the cap.

The sweep only finds *supported* front points (those on the convex hull), so a route that
is Pareto-optimal but sits in a concave dent of the front can be missed. With a dense lam
grid the gap is small, and the result is still a much stronger lower bound on temperature
than the sampled ORS candidates.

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
              url: str = OVERPASS_URL, sleep_s: float = 2.0, retries: int = 4) -> dict:
    """Overpass JSON for the walkable ways in (south, west, north, east), cached on disk."""
    q = overpass_query(*bbox)
    key = hashlib.sha1(q.encode()).hexdigest()[:16]
    f = cache_dir / f"osm_{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    cache_dir.mkdir(parents=True, exist_ok=True)
    delay = 10.0
    for attempt in range(retries + 1):
        r = requests.post(url, data={"data": q}, timeout=180,
                          headers={"User-Agent": "shadewalk-research/0.1"})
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


def heat_sweep(g: WalkGraph, src: int, dst: int, lams) -> list[GraphPath]:
    """Optimal path under each heat penalty; duplicates (same node sequence) collapsed."""
    if g.heat is None:
        raise ValueError("set edge heat first")
    n = len(g.lon)
    h0 = g.heat - g.heat.min()
    # edge lookup for path statistics
    key = {}
    for k, (a, b) in enumerate(zip(g.u, g.v)):
        key[(a, b)] = k
        key[(b, a)] = k
    out, seen = [], set()
    for lam in lams:
        w = g.length_m * (1.0 + lam * h0)
        m = csr_matrix((np.r_[w, w], (np.r_[g.u, g.v], np.r_[g.v, g.u])), shape=(n, n))
        _, pred = dijkstra(m, directed=True, indices=src, return_predecessors=True)
        nodes = _path_nodes(pred, src, dst)
        if not nodes or tuple(nodes) in seen:
            continue
        seen.add(tuple(nodes))
        es = np.array([key[(a, b)] for a, b in zip(nodes[:-1], nodes[1:])], dtype=int)
        L = float(g.length_m[es].sum())
        H = float((g.length_m[es] * g.heat[es]).sum() / L) if L > 0 else float("nan")
        out.append(GraphPath(float(lam), nodes, L, H,
                             [(float(g.lon[i]), float(g.lat[i])) for i in nodes]))
    return out


def default_lams() -> np.ndarray:
    return np.r_[0.0, np.geomspace(0.005, 50.0, 40)]


def trip_bbox(start, end, pad_frac: float = 0.6, min_pad_m: float = 600.0):
    """(south, west, north, east) around a trip, padded so detours have room."""
    d = float(haversine(start[0], start[1], end[0], end[1]))
    pad = max(min_pad_m, pad_frac * d)
    lat0 = 0.5 * (start[1] + end[1])
    dlat = pad / 111_320.0
    dlon = pad / (111_320.0 * math.cos(math.radians(lat0)))
    return (min(start[1], end[1]) - dlat, min(start[0], end[0]) - dlon,
            max(start[1], end[1]) + dlat, max(start[0], end[0]) + dlon)
