"""Detour filter + weighted score + minimum-cooling rule."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RouteStats:
    name: str
    distance_m: float
    mean_lst_c: float
    peak_lst_c: float
    shade_pct: float
    eligible: bool = True
    score: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Decision:
    chosen: RouteStats
    shortest: RouteStats
    ranked: list[RouteStats]
    reason: str


def _norm(v: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(v), np.nanmax(v)
    return np.zeros_like(v) if hi - lo < 1e-9 else (v - lo) / (hi - lo)


def decide(stats: list[RouteStats], weights: dict, max_detour: float | None = None,
           min_cooling_c: float | None = None, normalization: str = "per_trip",
           scales: dict | None = None) -> Decision:
    """Pick the lowest weighted score.

    max_detour and min_cooling_c are optional filters, both off (None) by default:
    max_detour drops candidates longer than that multiple of the shortest before scoring;
    min_cooling_c keeps the shortest route unless the winner is at least that much cooler.

    normalization:
      "per_trip"  each criterion min-max scaled across this trip's candidates, so the best
                  and worst candidate always get 0 and 1 however small the real difference.
      "fixed"     each criterion measured against the trip's shortest route and divided by
                  a scale shared by every trip (`scales`: heat_c, shade_pp, detour):
                      score = -w_h * cooling / heat_c - w_s * canopy_gain / shade_pp
                              + w_d * (length / shortest - 1) / detour
                  The shortest route scores 0, so a detour wins only if what it buys,
                  at the exchange rate the weights set, outweighs its extra length.
    """
    shortest = min(stats, key=lambda s: s.distance_m)
    for s in stats:
        s.eligible = max_detour is None or s.distance_m <= max_detour * shortest.distance_m + 1e-6
    el = [s for s in stats if s.eligible]

    if normalization == "fixed":
        if not scales:
            raise ValueError("fixed normalization needs scales {heat_c, shade_pp, detour}")
        for s in el:
            cool = (shortest.mean_lst_c - s.mean_lst_c) / scales["heat_c"]
            gain = (s.shade_pct - shortest.shade_pct) / scales["shade_pp"]
            det = (s.distance_m / shortest.distance_m - 1) / scales["detour"]
            s.score = float(-weights["heat"] * cool - weights["no_shade"] * gain
                            + weights["distance"] * det)
    elif normalization == "per_trip":
        heat = _norm(np.array([s.mean_lst_c for s in el]))
        shade = _norm(np.array([s.shade_pct for s in el]))
        dist = _norm(np.array([s.distance_m for s in el]))
        for s, h, sh, d in zip(el, heat, shade, dist):
            s.score = float(weights["heat"] * h + weights["no_shade"] * (1 - sh) + weights["distance"] * d)
    else:
        raise ValueError(f"unknown normalization {normalization!r}")

    best = min(el, key=lambda s: s.score)
    ranked = sorted(stats, key=lambda s: (s.score is None, s.score if s.score is not None else 0))

    if best is shortest:
        reason = "The shortest route is already the best-scoring eligible route."
    elif min_cooling_c is not None and shortest.mean_lst_c - best.mean_lst_c < min_cooling_c:
        gain = shortest.mean_lst_c - best.mean_lst_c
        reason = (f"{best.name} is only {gain:.1f} °C cooler (< {min_cooling_c} °C), so the shortest route is kept.")
        best = shortest
    else:
        reason = (
            f"{best.name} is {shortest.mean_lst_c - best.mean_lst_c:.1f} °C cooler for "
            f"+{best.distance_m - shortest.distance_m:.0f} m."
        )
    return Decision(best, shortest, ranked, reason)


def scoring_settings(cfg, filtered: bool = False) -> dict:
    """The `scoring` block, or with the legacy filters from `scoring_filtered` applied.

    Default is unfiltered. `filtered=True` reproduces the earlier results (1.3x detour cap,
    1 degC minimum cooling), which scripts write under a `_filtered` suffix."""
    sc = dict(cfg["scoring"])
    if filtered:
        sc.update(cfg.get("scoring_filtered", {}))
    return sc


def decide_with(stats: list[RouteStats], sc: dict, weights: dict | None = None,
                max_detour="cfg", min_cooling_c="cfg") -> Decision:
    """decide() with everything taken from a scoring-settings dict, any of it overridable."""
    return decide(stats, weights if weights is not None else sc["weights"],
                  sc["max_detour"] if max_detour == "cfg" else max_detour,
                  sc["min_cooling_c"] if min_cooling_c == "cfg" else min_cooling_c,
                  normalization=sc.get("normalization", "per_trip"), scales=sc.get("scales"))
