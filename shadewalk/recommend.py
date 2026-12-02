"""Recommend a walking route for *right now*, using the system clock in LA time."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import feature_groups as fg
from .config import Config
from .dataset import features_for, is_daytime
from .landcover import LandCover
from .routing import ORSClient, Route, densify
from .scoring import Decision, RouteStats, decide_with

# Groups whose values depend on the date and time, not just the place: weather and sun.
TIME_GROUPS = {"airtemp", "airtemp_x", "solar", "terrain"}


def groups_needed(features) -> list[str]:
    """The extra feature groups (beyond the base rasters) a model's columns come from."""
    return [g for g, cols in fg.GROUP_COLUMNS.items() if any(c in features for c in cols)]


def summer_dates(cfg: Config, step_days: int = 7) -> list[date]:
    """Every `step_days`-th local date fully inside the cached weather period.

    A time-aware model needs a date as well as an hour. Evaluations score a trip at a time
    of day on no particular date, so they average over these days: a typical summer day,
    rather than whichever single day happened to be picked.
    """
    times = fg._load_openmeteo(cfg)[2].tz_convert(cfg["timezone"])
    days = pd.Series(times.normalize()).value_counts()
    full = sorted(d.date() for d, n in days.items() if n == 24)
    return full[::step_days]


@dataclass
class Recommendation:
    local_time: datetime
    daytime: bool
    decision: Decision
    routes: dict[str, Route]
    target: str = "lst"

    def summary(self) -> str:
        d = self.decision
        head = "mean dLST" if self.target == "dlst" else "mean LST"
        lines = [f"Local time: {self.local_time:%Y-%m-%d %H:%M %Z}"]
        if not self.daytime:
            lines.append("Outside the daytime window: heat model not used, showing the shortest route.")
        lines.append(f"Recommended: {d.chosen.name} ({d.chosen.distance_m:.0f} m). {d.reason}")
        lines.append(f"{'route':<6}{'length':>9}{head:>10}{'peak':>8}{'shade':>8}{'score':>7}  status")
        for s in d.ranked:
            status = "chosen" if s is d.chosen else ("shortest" if s is d.shortest else ("ok" if s.eligible else "too long"))
            score = "-" if s.score is None else f"{s.score:.2f}"
            mean = "-" if np.isnan(s.mean_lst_c) else f"{s.mean_lst_c:.1f}C"
            peak = "-" if np.isnan(s.peak_lst_c) else f"{s.peak_lst_c:.1f}C"
            lines.append(
                f"{s.name:<6}{s.distance_m:>8.0f}m{mean:>10}{peak:>8}{s.shade_pct:>7.1f}%{score:>7}  {status}"
            )
        return "\n".join(lines)


class Recommender:
    def __init__(self, cfg: Config, model, router: ORSClient, landcover: LandCover,
                 features=None, target="lst", dates=None):
        self.cfg, self.router, self.lc = cfg, router, landcover
        # model.load returns (estimator, features, target); accept that tuple directly
        if isinstance(model, tuple):
            model, features, target = model
        self.model = model
        self.features = list(features) if features else features_for(cfg)
        # Base columns come from lat/lon/hour and the land-cover rasters; the extra groups
        # (buildings, weather interactions, terrain: the rf_v2 model) from shadewalk.feature_groups,
        # the same code that built the training columns.
        self.groups = groups_needed(self.features)
        extra = {c for g in self.groups for c in fg.GROUP_COLUMNS[g]}
        supported = {"lat", "lon", "hour", *landcover.samplers, *extra}
        unsupported = [c for c in self.features if c not in supported]
        if unsupported:
            raise ValueError(f"The router cannot compute {unsupported} at query time.")
        # Weather and sun position need a date, not just an hour. `dates` is the set of days
        # a route is scored on when no specific date is given (evaluations); the prediction
        # at each point is averaged over them.
        self.time_aware = bool(set(self.groups) & TIME_GROUPS)
        self.dates = list(dates) if dates else None
        # "dlst" predicts the within-scene anomaly. Routes are compared inside one
        # scene, so the anomaly orders them exactly as absolute temperature would.
        self.target = target

    def _design(self, base: pd.DataFrame, hour: float, dates) -> tuple[pd.DataFrame, int]:
        """Model input for every point on every date (rows grouped date by date)."""
        if not self.groups:
            return base[self.features], 1
        if self.time_aware and not dates:
            raise ValueError("This model uses weather and sun position: pass the dates to score on "
                             "(Recommender(..., dates=summer_dates(cfg))) or a datetime to recommend().")
        dates = list(dates) if self.time_aware else [None]
        tz = ZoneInfo(self.cfg["timezone"])
        frames = []
        for d in dates:
            f = base.copy()
            if d is not None:
                local = datetime.combine(d, time(0), tz) + timedelta(hours=float(hour))
                f["time_utc"] = pd.Timestamp(local).tz_convert("UTC")
            frames.append(f)
        big = fg.add_groups(pd.concat(frames, ignore_index=True), self.cfg, self.groups)
        return big[self.features], len(dates)

    def _stats(self, route: Route, hour: float, use_model: bool, dates=None) -> RouteStats:
        pts = densify(route.coords, self.cfg["routing"]["sample_spacing_m"])
        lc = self.lc.features(pts[:, 0], pts[:, 1])
        canopy = np.nan_to_num(lc["canopy_pct"], nan=0.0)
        mean_t = peak_t = float("nan")
        if use_model:
            cols = {"lat": pts[:, 1], "lon": pts[:, 0], "hour": hour}
            for name, vals in lc.items():
                # a route can clip a nodata pixel; fall back to the route's own mean
                fill = float(np.nanmean(vals)) if np.isfinite(vals).any() else 0.0
                cols[name] = np.nan_to_num(vals, nan=fill)
            X, n_days = self._design(pd.DataFrame(cols), hour, dates or self.dates)
            # one prediction per point per day; average the days, then summarise the route
            t = self.model.predict(X).reshape(n_days, len(pts)).mean(axis=0)
            mean_t, peak_t = float(t.mean()), float(t.max())
        return RouteStats(route.name, route.distance_m, mean_t, peak_t, float(canopy.mean()))

    def recommend(self, start: tuple[float, float], end: tuple[float, float], now: datetime | None = None) -> Recommendation:
        tz = ZoneInfo(self.cfg["timezone"])
        local = (now or datetime.now(tz)).astimezone(tz)
        hour = local.hour + local.minute / 60.0
        day = is_daytime(hour, self.cfg)

        # A time-aware model scores today's weather when the cache has it; otherwise it falls
        # back to the typical-summer-day dates (a live forecast feed is not wired in yet).
        dates, note = None, ""
        if day and self.time_aware:
            if self._weather_covers(local):
                dates = [local.date()]
            else:
                dates = self.dates or summer_dates(self.cfg)
                note = (f" Heat predicted for a typical summer day at this hour ({len(dates)} cached "
                        f"days); no weather data for {local:%Y-%m-%d}.")

        routes = self.router.candidates(start, end)
        stats = [self._stats(r, hour, use_model=day, dates=dates) for r in routes]

        if day:
            sc = self.cfg["scoring"]
            decision = decide_with(stats, sc)
            decision.reason += note
        else:
            shortest = min(stats, key=lambda s: s.distance_m)
            decision = Decision(shortest, shortest, sorted(stats, key=lambda s: s.distance_m),
                                "Night-time: safety/lighting scoring is future work.")
        return Recommendation(local, day, decision, {r.name: r for r in routes}, self.target)

    def _weather_covers(self, local: datetime) -> bool:
        times = fg._load_openmeteo(self.cfg)[2]
        t = pd.Timestamp(local).tz_convert("UTC")
        return bool(times[0] <= t <= times[-1])
