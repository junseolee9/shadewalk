"""Every figure in the report, regenerated from the saved tables and the training CSV.

    python -m scripts.make_figures

Run after build_dataset, train, experiments and (for the route maps) evaluate_routes.
Figures whose inputs are missing are skipped with a note rather than crashing.
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from shadewalk.config import load_config  # noqa: E402
from shadewalk.dataset import features_for  # noqa: E402

log = logging.getLogger(__name__)

# categorical slots and a one-hue sequential ramp, used consistently across figures
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#3987e5", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("bu_rd", ["#184f95", "#86b6ef", "#f0efec", "#ec835a", "#d03b3b"])
plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def save(fig, out: Path, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log.info("  %s", name)


def fig_lst_distribution(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(df["lst_c"], bins=80, color=C[0], edgecolor="none")
    ax[0].set_xlabel("land surface temperature (°C)")
    ax[0].set_ylabel("pixels")
    ax[0].set_title("Absolute LST")
    ax[1].hist(df["dlst_c"], bins=80, color=C[2], edgecolor="none")
    ax[1].set_xlabel("ΔLST = LST − scene mean (°C)")
    ax[1].set_title("Within-scene anomaly")
    save(fig, out, "lst_distribution.png")


def fig_scene_means(df, out):
    g = (df.groupby("granule")
           .agg(mean_lst=("lst_c", "mean"), hour=("hour", "first"), date=("date", "first"))
           .reset_index())
    g["date"] = pd.to_datetime(g["date"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(g["date"], g["mean_lst"], s=28, color=C[0])
    ax[0].set_xlabel("date")
    ax[0].set_ylabel("scene mean LST (°C)")
    ax[0].set_title("Scene mean by date")
    ax[0].tick_params(axis="x", rotation=30)
    ax[1].scatter(g["hour"], g["mean_lst"], s=28, color=C[1])
    ax[1].set_xlabel("local hour of overpass")
    ax[1].set_title("Scene mean by time of day")
    save(fig, out, "scene_means.png")


def fig_variance_decomposition(df, out):
    """The diagnosis that motivated the ΔLST target."""
    between = df.groupby("granule")["lst_c"].transform("mean")
    tot = df["lst_c"].var()
    shares = [100 * between.var() / tot, 100 * (df["lst_c"] - between).var() / tot]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.barh(["between scenes\n(day / weather)", "within a scene\n(what routing needs)"],
                   shares, color=[C[1], C[2]], height=0.55)
    for b, s in zip(bars, shares):
        ax.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{s:.1f}%",
                va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of total LST variance (%)")
    ax.set_title("Where the temperature variance lives")
    save(fig, out, "variance_decomposition.png")


def fig_landcover_scatter(df, out):
    s = df.sample(min(len(df), 25000), random_state=0)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.4))
    for j, (col, label) in enumerate((("canopy_100m", "tree canopy within 100 m (%)"),
                                      ("impervious_100m", "impervious within 100 m (%)"))):
        for i, (ycol, ylab) in enumerate((("lst_c", "LST (°C)"), ("dlst_c", "ΔLST (°C)"))):
            a = ax[i][j]
            a.scatter(s[col], s[ycol], s=3, alpha=0.08, color=C[j], edgecolors="none")
            b = s.groupby(pd.cut(s[col], np.arange(0, 101, 5)), observed=False)[ycol].mean()
            centres = [iv.mid for iv in b.index]
            a.plot(centres, b.values, color="#0b0b0b", linewidth=2, label="binned mean")
            a.set_xlabel(label)
            a.set_ylabel(ylab)
            a.set_title(f"r = {s[col].corr(s[ycol]):+.3f}", fontsize=9)
            if i == 0 and j == 0:
                a.legend(fontsize=8)
    save(fig, out, "landcover_vs_lst.png")


def fig_correlation(df, features, out):
    cols = [c for c in features if c in df] + ["lst_c", "dlst_c"]
    m = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(m.iloc[i, j]) > 0.55 else "#0b0b0b")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Feature correlation")
    save(fig, out, "correlation_matrix.png")


def fig_boxplots(df, features, out):
    cols = [c for c in features if c in df]
    raw = df[cols]
    std = (raw - raw.mean()) / raw.std()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, data, title in ((ax[0], raw, "Raw features"), (ax[1], std, "Standardised features")):
        bp = a.boxplot([data[c].dropna() for c in cols], showfliers=False,
                       patch_artist=True, medianprops={"color": "#0b0b0b"})
        a.set_xticks(range(1, len(cols) + 1), cols)
        for patch, c in zip(bp["boxes"], C * 3):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        a.set_title(title)
        a.tick_params(axis="x", rotation=55)
    save(fig, out, "feature_boxplots.png")


def fig_scene_maps(df, out):
    """One scene: observed LST, canopy, and the anomaly the model is asked to learn."""
    key = df.groupby("granule").size().idxmax()
    s = df[df["granule"] == key]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, col, cmap, label in ((ax[0], "lst_c", SEQ, "LST (°C)"),
                                (ax[1], "canopy_100m", SEQ, "canopy within 100 m (%)"),
                                (ax[2], "dlst_c", DIV, "ΔLST (°C)")):
        v = s[col]
        lim = max(abs(v.min()), abs(v.max())) if col == "dlst_c" else None
        sc = a.scatter(s["lon"], s["lat"], c=v, s=2.4, cmap=cmap, edgecolors="none",
                       vmin=-lim if lim else None, vmax=lim if lim else None)
        fig.colorbar(sc, ax=a, shrink=0.82, label=label)
        a.set_xlabel("longitude")
        a.grid(alpha=0.2)
    ax[0].set_ylabel("latitude")
    fig.suptitle(f"Scene {s['date'].iloc[0]} at {s['hour'].iloc[0]:.1f} h local", y=1.02, fontsize=10)
    save(fig, out, "scene_maps.png")


def fig_predicted_map(df, cfg, out):
    from shadewalk import model as M
    try:
        mdl, feats, target = M.load(cfg)
    except FileNotFoundError:
        log.info("  (skip predicted_map: no trained model)")
        return
    key = df.groupby("granule").size().idxmax()
    s = df[df["granule"] == key].copy()
    s["pred"] = mdl.predict(s[feats])
    truth_col = "dlst_c" if target == "dlst" else "lst_c"
    lim = float(np.nanpercentile(np.abs(s[truth_col]), 99))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, col, title in ((ax[0], truth_col, "observed"), (ax[1], "pred", "predicted")):
        sc = a.scatter(s["lon"], s["lat"], c=s[col], s=2.4, cmap=DIV, vmin=-lim, vmax=lim,
                       edgecolors="none")
        fig.colorbar(sc, ax=a, shrink=0.82, label=f"{'Δ' if target == 'dlst' else ''}LST (°C)")
        a.set_title(title)
        a.set_xlabel("longitude")
    ax[0].set_ylabel("latitude")
    save(fig, out, "predicted_map.png")


def fig_actual_vs_predicted(df, cfg, out):
    from sklearn.metrics import r2_score

    from shadewalk import model as M
    try:
        mdl, feats, target = M.load(cfg)
    except FileNotFoundError:
        log.info("  (skip actual_vs_predicted: no trained model)")
        return
    tr, te = next(M.iter_folds(df, cfg["model"].get("eval_split", "spatial_temporal"), cfg, 3))
    s = df.iloc[te]
    s = s.sample(min(len(s), 20000), random_state=0)
    col = "dlst_c" if target == "dlst" else "lst_c"
    p = mdl.predict(s[feats])
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(s[col], p, s=3, alpha=0.1, color=C[0], edgecolors="none")
    lo, hi = float(min(s[col].min(), p.min())), float(max(s[col].max(), p.max()))
    ax.plot([lo, hi], [lo, hi], color="#0b0b0b", linewidth=1.2, linestyle="--", label="y = x")
    ax.set_xlabel(f"observed {'ΔLST' if target == 'dlst' else 'LST'} (°C)")
    ax.set_ylabel("predicted (°C)")
    ax.set_title(f"Held-out fold, R² = {r2_score(s[col], p):.3f}")
    ax.legend(fontsize=8)
    save(fig, out, "actual_vs_predicted.png")


def fig_model_comparison(tables, out):
    f = tables / "model_comparison.csv"
    if not f.exists():
        log.info("  (skip model_comparison: run scripts.experiments)")
        return
    d = pd.read_csv(f)
    for target in d["target"].unique():
        sub = d[d["target"] == target]
        models = sorted(sub["model"].unique())
        splits = [s for s in ("random", "spatial", "temporal", "spatial_temporal")
                  if s in set(sub["split"])]
        fig, ax = plt.subplots(figsize=(8.4, 3.8))
        w = 0.8 / len(models)
        x = np.arange(len(splits))
        for i, m in enumerate(models):
            vals = [sub[(sub.split == s) & (sub.model == m)]["r2_mean"].mean() for s in splits]
            errs = [sub[(sub.split == s) & (sub.model == m)]["r2_std"].mean() for s in splits]
            ax.bar(x + i * w - 0.4 + w / 2, vals, w, yerr=errs, capsize=2,
                   label=m, color=C[i % len(C)])
        ax.set_xticks(x, splits, rotation=12)
        ax.axhline(0, color="#0b0b0b", linewidth=0.8)
        ax.set_ylabel("R² (mean ± sd over folds)")
        ax.set_title(f"target = {target}")
        ax.legend(fontsize=7.5, ncol=3)
        save(fig, out, f"model_comparison_{target}.png")


def fig_importance(tables, out):
    f = tables / "importance.csv"
    if not f.exists():
        log.info("  (skip importance: run scripts.experiments)")
        return
    d = pd.read_csv(f).sort_values("permutation_mean")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.barh(y - 0.19, d["impurity"], 0.36, label="impurity (train)", color=C[3])
    ax.barh(y + 0.19, d["permutation_mean"], 0.36, xerr=d["permutation_std"], capsize=2,
            label="permutation (test)", color=C[0])
    ax.set_yticks(y, d["feature"])
    ax.set_xlabel("importance")
    ax.set_title("Feature importance, two ways")
    ax.legend(fontsize=8)
    save(fig, out, "feature_importance.png")


def fig_robustness(tables, out):
    """Per-date spread, feature ablation, and the within-scene ranking distribution."""
    need = ["lodo_cv.csv", "ablation_full.csv", "ranking_check.csv"]
    if not all((tables / f).exists() for f in need):
        log.info("  (skip robustness: run scripts.robustness)")
        return
    lodo = pd.read_csv(tables / "lodo_cv.csv")
    abl = pd.read_csv(tables / "ablation_full.csv")
    rank = pd.read_csv(tables / "ranking_check.csv")

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # (a) one point per held-out date, so the spread is visible rather than averaged
    for i, (name, g) in enumerate(lodo.groupby("model")):
        g = g.sort_values("held_out_date")
        ax[0].plot(range(len(g)), g["r2"], "o-", color=C[i], label=name, markersize=5, linewidth=1.4)
        ax[0].axhline(g["r2"].mean(), color=C[i], linestyle=":", linewidth=1.2)
    ax[0].axhline(0, color="#0b0b0b", linewidth=0.9)
    ax[0].set_xlabel("held-out date (chronological)")
    ax[0].set_ylabel("$R^2$ on that date")
    ax[0].set_title("Leave-one-date-out: per-date $R^2$")
    ax[0].legend(fontsize=8)

    # (b) what each feature is actually worth
    rf = abl[(abl["model"] == "RandomForest") & (abl["dropped"] != "(none: all features)")]
    rf = rf.sort_values("delta_vs_full")
    y = np.arange(len(rf))
    cols = [C[7] if d < -0.02 else C[0] if d < -0.005 else MUTED_GREY for d in rf["delta_vs_full"]]
    ax[1].barh(y, rf["delta_vs_full"], color=cols, height=0.65)
    ax[1].set_yticks(y, rf["dropped"], fontsize=8)
    ax[1].axvline(0, color="#0b0b0b", linewidth=0.9)
    ax[1].set_xlabel("$\\Delta R^2$ when the feature is removed")
    ax[1].set_title("Leave-one-feature-out (random forest)")

    # (c) ranking quality is the quantity routing needs
    for i, (name, g) in enumerate(rank.groupby("model")):
        ax[2].hist(g["pairwise_acc"], bins=18, alpha=0.6, color=C[i], label=name)
    ax[2].axvline(0.5, color="#0b0b0b", linestyle="--", linewidth=1.2, label="chance")
    ax[2].set_xlabel("pairwise accuracy within a held-out scene")
    ax[2].set_ylabel("scenes")
    ax[2].set_title("Can it order two locations correctly?")
    ax[2].legend(fontsize=8)
    save(fig, out, "robustness.png")


MUTED_GREY = "#898781"


def fig_route_examples(cfg, out):
    """Shortest vs recommended path for a couple of representative pairs."""
    import json as _json

    from shadewalk import model as M
    from shadewalk.landcover import LandCover
    from shadewalk.recommend import Recommender
    from shadewalk.routing import ORSClient, Route
    from shadewalk.scoring import decide_with

    ev = cfg.path("reports", "tables_dir") / "route_eval.csv"
    root = cfg.path("data", "dataset_csv").parent.parent / "cache" / "routes"
    # route_eval.csv is the stratified design; pair numbers repeat across designs
    # (stratified, cross, venues), so only that design's cache folder may be searched
    by_id = {int(p.stem.split("_")[1]): p for p in root.glob("*/stratified/pair_*.json")}
    if not ev.exists() or not by_id:
        log.info("  (skip route_examples: run scripts.evaluate_routes)")
        return
    d = pd.read_csv(ev)
    # one modest detour and the largest cooling overall, on different pairs
    ch = d[d["changed"]].sort_values("mean_drop_c", ascending=False)
    first = ch[ch["detour_pct"] <= 30].head(1)
    rest = ch[~ch["pair"].isin(first["pair"])].head(1)
    picks = pd.concat([first, rest])
    if picks.empty:
        log.info("  (skip route_examples: no pair where the route changed)")
        return

    lc = LandCover.from_config(cfg)
    # cached routes only: no API call is made, so no key is needed
    rec = Recommender(cfg, M.load(cfg), ORSClient(cfg, api_key="offline-no-calls"), lc)
    sc = cfg["scoring"]
    fig, axes = plt.subplots(1, len(picks), figsize=(5.4 * len(picks), 4.6), squeeze=False)
    for a, (_, row) in zip(axes[0], picks.iterrows()):
        hit = by_id.get(int(row["pair"]))
        if hit is None:
            continue
        blob = _json.loads(hit.read_text())
        cap = cfg["routing"].get("max_candidates")
        route_dicts = blob["routes"][:cap] if cap else blob["routes"]
        routes = [Route(r["name"], [tuple(c) for c in r["coords"]], r["distance_m"], r["source"])
                  for r in route_dicts]
        stats = [rec._stats(r, row["hour"], True) for r in routes]  # figure only; shade not needed
        dec = decide_with(stats, sc)
        for r in routes:
            lon, lat = zip(*r.coords)
            if r.name == dec.chosen.name:
                a.plot(lon, lat, color=C[2], linewidth=3.2, label="recommended", zorder=3)
            elif r.name == dec.shortest.name:
                a.plot(lon, lat, color="#0b0b0b", linewidth=2, linestyle="--",
                       label="shortest", zorder=4)
            else:
                a.plot(lon, lat, color="#898781", linewidth=1.1, alpha=0.7, zorder=1)
        a.set_title(f"pair {int(row['pair'])} at {int(row['hour'])}:00 — "
                    f"{row['mean_drop_c']:.1f}°C cooler, +{row['detour_pct']:.0f}% longer",
                    fontsize=8.5)
        a.set_xlabel("longitude")
        a.ticklabel_format(useOffset=False)
        a.xaxis.set_major_locator(plt.MaxNLocator(4))
        a.legend(fontsize=8)
    axes[0][0].set_ylabel("latitude")
    lc.close()
    save(fig, out, "route_examples.png")


def fig_pipeline(out):
    """The pipeline as a diagram: what enters the model, and what the router does with it."""
    boxes = [
        (0.03, 0.72, "ECOSTRESS L2T LSTE\n70 m, 131 granules\nLST, QC, cloud, water, err", C[0]),
        (0.03, 0.40, "NLCD 30 m\ncanopy, impervious", C[2]),
        (0.03, 0.10, "ECOSTRESS height\n$\\rightarrow$ elevation, coast distance", C[4]),
        (0.28, 0.52, "Masking + cleaning\nQC, cloud, water, $\\leq$2 K,\n30 % valid scene, 4$\\times$MAD",
         "#8a8a8a"),
        (0.28, 0.16, "100 m neighbourhood\nmeans (7$\\times$7 window)", "#8a8a8a"),
        (0.50, 0.34, "Fused table\n243,468 rows\n62 scenes, 18 dates\n6 features", C[3]),
        (0.71, 0.60, "Target choice\nLST vs $\\Delta$LST\n(75 % of variance\nis between scenes)", C[1]),
        (0.71, 0.26, "Random forest\nstrict spatial+temporal CV\n$R^2$ 0.348, 12 MB", C[1]),
        (0.90, 0.42, "Route scoring\n50 m samples,\nweighted score,\nno hard filters", C[6]),
    ]
    arrows = [(0, 3), (1, 4), (2, 4), (3, 5), (4, 5), (5, 6), (6, 7), (7, 8)]
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    w, h, placed = 0.185, 0.26, []
    for x, y, text, colour in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=colour, alpha=0.14,
                                   edgecolor=colour, linewidth=1.4, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.4, zorder=3)
        placed.append((x, y))
    for a, b in arrows:
        x1, y1 = placed[a][0] + w, placed[a][1] + h / 2
        x2, y2 = placed[b][0], placed[b][1] + h / 2
        ax.annotate("", (x2, y2), (x1, y1), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1,
                                    connectionstyle="arc3,rad=0.06"))
    ax.set_xlim(0, 1.12)
    ax.set_ylim(0.03, 1.02)
    ax.axis("off")
    ax.grid(False)
    save(fig, out, "pipeline.png")


def _pareto_mask(cost):
    """Boolean mask of Pareto-optimal rows; every column is to be minimised."""
    keep = np.ones(len(cost), dtype=bool)
    for i in range(len(cost)):
        if not keep[i]:
            continue
        dominated = np.all(cost <= cost[i], axis=1) & np.any(cost < cost[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


def fig_multiobjective(tables, out, sfx="_v2"):
    """Routing as a multi-objective problem: the tradeoff surface, not one weighted score.
    `sfx` picks the model's tables: "_v2" (20 features, what the paper reports) or "" (6)."""
    parts = [p for p in (f"route_ranked{sfx}.csv", f"route_ranked_cross{sfx}.csv") if (tables / p).exists()]
    if not parts:
        log.info("  (skipped multiobjective: no route_ranked*.csv)")
        return
    r = pd.concat([pd.read_csv(tables / p).assign(source=p) for p in parts], ignore_index=True)
    r = r.dropna(subset=["mean_lst_c", "distance_m"])
    shortest = (r.sort_values("distance_m").groupby(["source", "pair", "hour"]).head(1)
                 .set_index(["source", "pair", "hour"])["mean_lst_c"])
    key = list(zip(r["source"], r["pair"], r["hour"]))
    r["drop_c"] = shortest.reindex(key).to_numpy() - r["mean_lst_c"].to_numpy()
    r["detour_pct"] = r.groupby(["source", "pair", "hour"])["distance_m"].transform(
        lambda d: 100 * (d / d.min() - 1))
    # Pareto front over (hotter is worse, longer is worse, less canopy is worse)
    front = np.zeros(len(r), dtype=bool)
    for _, g in r.groupby(["source", "pair", "hour"]):
        cost = np.column_stack([g["mean_lst_c"], g["distance_m"], -g["shade_pct"]])
        front[r.index.get_indexer(g.index)] = _pareto_mask(cost)
    r["pareto"] = front

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    # (a) the tradeoff surface, with what the filters remove
    styles = {"shortest": ("o", C[7], "shortest (baseline)"), "chosen": ("*", C[2], "recommended"),
              "ok": ("o", C[0], "eligible candidate"), "too long": ("x", "#9a9a9a", "cut by $\\tau$=1.3")}
    for st, (m, col, lab) in styles.items():
        s = r[r["status"] == st]
        if s.empty:
            continue
        ax[0].scatter(s["detour_pct"], s["drop_c"], marker=m, s=70 if st == "chosen" else 18,
                      c=col, alpha=0.75, label=lab, zorder=3 if st == "chosen" else 2)
    p = r[r["pareto"]]
    ax[0].scatter(p["detour_pct"], p["drop_c"], s=120, facecolors="none",
                  edgecolors=C[1], linewidths=0.8, label="Pareto-optimal", zorder=1)
    ax[0].axvline(30, color="#9a9a9a", ls=":", lw=1, label="old 1.3× cap (reference only)")
    xmax = 150
    off = int((r["detour_pct"] > xmax).sum())
    ax[0].set_xlim(-4, xmax)
    if off:
        ax[0].annotate(f"{off} candidates beyond {xmax}%\n(max {r['detour_pct'].max():.0f}%)",
                       (0.97, 0.04), xycoords="axes fraction", ha="right", fontsize=6.4,
                       color="#666666")
    ax[0].set_xlabel("detour over shortest route (%)")
    ax[0].set_ylabel("predicted cooling vs shortest (°C)")
    ax[0].set_title("(a) tradeoff surface, all candidates")
    ax[0].legend(fontsize=6.4, loc="upper left")

    # (b) parallel coordinates over the three criteria, normalised per candidate set
    crit = ["mean_lst_c", "distance_m", "shade_pct"]
    labels = ["predicted\ntemperature", "distance", "canopy\n(higher better)"]
    trips = list(r.groupby(["source", "pair", "hour"]))
    rng_ = np.random.default_rng(0)
    sample = [trips[i] for i in rng_.choice(len(trips), min(70, len(trips)), replace=False)]
    for _, g in sample:
        v = g[crit].to_numpy(dtype=float)
        rng = v.max(0) - v.min(0)
        n = np.where(rng > 1e-9, (v - v.min(0)) / np.where(rng > 1e-9, rng, 1), 0.5)
        n[:, 2] = 1 - n[:, 2]                       # plot every axis as "lower is better"
        for row, st in zip(n, g["status"]):
            col = {"chosen": C[2], "shortest": C[7], "too long": "#c9c9c9"}.get(st, C[0])
            ax[1].plot([0, 1, 2], row, color=col, alpha=0.5 if st in ("ok",) else 0.85,
                       lw=1.6 if st == "chosen" else 0.7, zorder=3 if st == "chosen" else 2)
    ax[1].set_xticks([0, 1, 2])
    ax[1].set_xticklabels(labels, fontsize=7.5)
    ax[1].set_ylabel("normalised within candidate set\n(0 = best)")
    ax[1].set_title(f"(b) parallel coordinates, {len(sample)} sampled trips")
    ax[1].grid(axis="x", alpha=0.4)

    # (c) one trip where the recommendation actually moved, so the radial plot has a story
    moved = r.groupby(["source", "pair", "hour"]).filter(
        lambda g: ((g["status"] == "chosen") & (g["detour_pct"] > 0)).any())
    pick = moved if not moved.empty else r
    best = pick.loc[pick.groupby(["source", "pair", "hour"])["drop_c"].transform("max").idxmax()]
    g = r[(r["source"] == best["source"]) & (r["pair"] == best["pair"])
          & (r["hour"] == best["hour"])]
    axr = fig.add_subplot(1, 3, 3, polar=True)
    ax[2].remove()
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False)
    v = g[crit].to_numpy(dtype=float)
    rng = v.max(0) - v.min(0)
    n = np.where(rng > 1e-9, 1 - (v - v.min(0)) / np.where(rng > 1e-9, rng, 1), 0.5)
    n[:, 2] = 1 - n[:, 2]                           # canopy: more is better
    n = np.column_stack([n, 1 - g["detour_pct"].to_numpy() / max(1e-9, g["detour_pct"].max())])
    for row, name, st in zip(n, g["route"], g["status"]):
        vals = np.r_[row, row[0]]
        col = {"chosen": C[2], "shortest": C[7], "too long": "#b9b9b9"}.get(st, C[0])
        axr.plot(np.r_[ang, ang[0]], vals, color=col, lw=1.8 if st == "chosen" else 1.0,
                 label=f"{name} ({st})")
        axr.fill(np.r_[ang, ang[0]], vals, color=col, alpha=0.08)
    axr.set_xticks(ang)
    axr.set_xticklabels(["cooler", "shorter", "more canopy", "less detour"], fontsize=7)
    axr.set_yticklabels([])
    axr.set_title(f"(c) pair {int(best['pair'])} at {int(best['hour'])}:00\n"
                  "(1 = best in this candidate set)", fontsize=8.5)
    axr.legend(fontsize=6.2, loc="upper right", bbox_to_anchor=(1.28, 1.14))
    save(fig, out, "multiobjective.png")

    n_front = r.groupby(["source", "pair", "hour"])["pareto"].sum()
    log.info("  Pareto-optimal candidates per trip: mean %.2f of %.2f",
             n_front.mean(), r.groupby(["source", "pair", "hour"]).size().mean())


def fig_venue_multiobjective(tables, out, cap=1.3):
    """The venue trips as a multi-objective problem, on the *observed* June--July surface.

    Same layout and conventions as fig_multiobjective (tradeoff surface, parallel
    coordinates, radial plots), but every candidate is scored on ECOSTRESS rather than the
    model, the parallel coordinates carry the model's prediction next to the observation,
    and the radial plots show one representative trip per intervention class.
    Needs venue_route_exposure.csv / venue_trip_exposure.csv / venue_priority.csv
    (scripts.venue_exposure); observed_vs_predicted_routes.csv is optional.
    """
    need = ["venue_route_exposure.csv", "venue_trip_exposure.csv", "venue_priority.csv"]
    if not all((tables / n).exists() for n in need):
        log.info("  (skipped venue_multiobjective: run scripts.venue_exposure first)")
        return
    r = pd.read_csv(tables / need[0])
    tr = pd.read_csv(tables / need[1]).set_index("pair")
    pri = pd.read_csv(tables / need[2])
    r = r[r["pair"].isin(tr.index)].dropna(subset=["mean_dlst_c"]).copy()
    pf = tables / "observed_vs_predicted_routes.csv"
    has_pred = pf.exists()
    if has_pred:
        p = pd.read_csv(pf)
        p = p[p["mode"] == "venues"].groupby(["pair", "route"])["pred_dlst_c"].mean()
        r = r.merge(p.rename("pred_dlst_c"), left_on=["pair", "route"], right_index=True,
                    how="left")
        has_pred = r["pred_dlst_c"].notna().mean() > 0.5

    short_m = r["pair"].map(tr["shortest_m"])
    r["detour_pct"] = 100 * (r["distance_m"] / short_m - 1)
    r["drop_c"] = r["pair"].map(tr["shortest_dlst_c"]) - r["mean_dlst_c"]
    r["status"] = "ok"
    r.loc[r["detour_pct"] > 100 * (cap - 1) + 1e-6, "status"] = "beyond cap"
    r.loc[r["route"] == r["pair"].map(tr["coolest_route"]), "status"] = "coolest in cap"
    r.loc[r["route"] == r["pair"].map(tr["shortest_route"]), "status"] = "shortest"
    front = np.zeros(len(r), dtype=bool)
    for _, g in r.groupby("pair"):
        cost = np.column_stack([g["mean_dlst_c"], g["distance_m"], -g["canopy_pct"]])
        front[r.index.get_indexer(g.index)] = _pareto_mask(cost)
    r["pareto"] = front
    col_of = {"coolest in cap": C[2], "shortest": C[7], "beyond cap": "#c9c9c9", "ok": C[0]}

    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05])
    ax_a, ax_b = fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])

    # (a) tradeoff surface
    styles = {"shortest": ("o", C[7], "shortest (default walk)"),
              "coolest in cap": ("*", C[2], f"coolest within {cap:g}×"),
              "ok": ("o", C[0], "other candidate"),
              "beyond cap": ("x", "#9a9a9a", f"beyond {cap:g}×")}
    for st, (m, col, lab) in styles.items():
        s = r[r["status"] == st]
        if not s.empty:
            ax_a.scatter(s["detour_pct"], s["drop_c"], marker=m, s=70 if m == "*" else 18,
                         c=col, alpha=0.75, label=lab, zorder=3 if m == "*" else 2)
    pp = r[r["pareto"]]
    ax_a.scatter(pp["detour_pct"], pp["drop_c"], s=120, facecolors="none", edgecolors=C[1],
                 linewidths=0.8, label="Pareto-optimal", zorder=1)
    ax_a.axvline(100 * (cap - 1), color="#9a9a9a", ls=":", lw=1,
                 label=f"{cap:g}× cap (defines reachable cooling)")
    ax_a.axhline(0, color="#777777", lw=0.8)
    xmax = 150
    off = int((r["detour_pct"] > xmax).sum())
    ax_a.set_xlim(-4, xmax)
    if off:
        ax_a.annotate(f"{off} candidates beyond {xmax}%\n(max {r['detour_pct'].max():.0f}%)",
                      (0.97, 0.04), xycoords="axes fraction", ha="right", fontsize=6.4,
                      color="#666666")
    ax_a.set_xlabel("detour over shortest route (%)")
    ax_a.set_ylabel("observed cooling vs shortest (°C)")
    ax_a.set_title(f"(a) tradeoff surface, {r['pair'].nunique()} venue trips, "
                   f"{len(r)} candidates (observed June–July)", fontsize=9.5)
    ax_a.legend(fontsize=6.4, loc="upper right", framealpha=0.9)

    # (b) parallel coordinates, predicted and observed side by side
    crit = (["pred_dlst_c"] if has_pred else []) + ["mean_dlst_c", "distance_m", "canopy_pct"]
    labels = ((["model-predicted\ntemperature"] if has_pred else [])
              + ["observed\ntemperature", "distance", "canopy\n(higher better)"])
    trips = list(r.groupby("pair"))
    rng_ = np.random.default_rng(0)
    sample = [trips[i] for i in rng_.choice(len(trips), min(40, len(trips)), replace=False)]
    xs = np.arange(len(crit))
    alpha_of = {"ok": 0.45, "beyond cap": 0.3, "shortest": 0.85, "coolest in cap": 0.9}
    for _, g in sample:
        v = g[crit].to_numpy(dtype=float)
        span = v.max(0) - v.min(0)
        n = np.where(span > 1e-9, (v - v.min(0)) / np.where(span > 1e-9, span, 1), 0.5)
        n[:, -1] = 1 - n[:, -1]                    # canopy: plot as "lower is better"
        for row, st in zip(n, g["status"]):
            if np.isnan(row).any():
                continue
            ax_b.plot(xs, row, color=col_of[st], alpha=alpha_of[st],
                      lw=1.6 if st == "coolest in cap" else 0.7,
                      zorder=3 if st == "coolest in cap" else 2)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(labels, fontsize=7.5)
    ax_b.set_ylabel("normalised within candidate set\n(0 = best)")
    ax_b.set_title(f"(b) parallel coordinates, {len(sample)} sampled venue trips"
                   + ("\n(lines that stay level across the first two axes: model and "
                      "satellite agree)" if has_pred else ""), fontsize=9.5)
    ax_b.grid(axis="x", alpha=0.4)

    # (c-e) one representative trip per intervention class, as radial plots
    classes = ["shade infrastructure", "cool-route wayfinding + shade", "lower priority"]
    ok = pri[~pri["low_sample"].astype(bool)]
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False)
    for k, cls in enumerate(classes):
        axr = fig.add_subplot(gs[1, 2 * k:2 * k + 2], polar=True)
        cand = ok[ok["priority_class"] == cls].sort_values("approach_dlst_c", ascending=False)
        if cand.empty:
            axr.set_title(f"({'cde'[k]}) {cls}: no venue", fontsize=8.5)
            axr.set_xticks([])
            axr.set_yticks([])
            continue
        venue = cand.iloc[0]["venue"]
        vt = tr[tr["venue"] == venue]
        mean_reach = vt["reachable_cooling_c"].mean()
        pair = int((vt["reachable_cooling_c"] - mean_reach).abs().idxmin())   # typical trip
        g = r[r["pair"] == pair].sort_values("distance_m")
        v = g[["mean_dlst_c", "distance_m", "canopy_pct", "hot_share"]].to_numpy(dtype=float)
        span = v.max(0) - v.min(0)
        n = np.where(span > 1e-9, 1 - (v - v.min(0)) / np.where(span > 1e-9, span, 1), 0.5)
        n[:, 2] = 1 - n[:, 2]                      # canopy: more is better
        for row, name, st in zip(n, g["route"], g["status"]):
            vals = np.r_[row, row[0]]
            axr.plot(np.r_[ang, ang[0]], vals, color=col_of[st],
                     lw=1.8 if st in ("coolest in cap", "shortest") else 0.9,
                     label=f"{name} ({st})")
            axr.fill(np.r_[ang, ang[0]], vals, color=col_of[st], alpha=0.06)
        axr.set_xticks(ang)
        axr.set_xticklabels(["cooler", "shorter", "more canopy", "fewer hot\nstretches"],
                            fontsize=7)
        axr.set_yticklabels([])
        short = venue.replace(" Los Angeles", "").replace(" Recreation Area", "")
        row = tr.loc[pair]
        axr.set_title(f"({'cde'[k]}) {cls}: {short}\ntrip {pair}, "
                      f"{row['reachable_cooling_c']:+.2f} °C reachable, "
                      f"approach {row['shortest_dlst_c']:+.1f} °C", fontsize=8)
        axr.legend(fontsize=5.6, loc="upper right", bbox_to_anchor=(1.42, 1.12))
    save(fig, out, "venue_multiobjective.png")

    n_front = r.groupby("pair")["pareto"].sum()
    log.info("  venue trips: Pareto-optimal candidates per trip: mean %.2f of %.2f",
             n_front.mean(), r.groupby("pair").size().mean())


def fig_venues(tables, out):
    """Venue heat against the cooling a router could actually reach there."""
    f, g = tables / "venue_summary.csv", tables / "venue_routes.csv"
    if not (f.exists() and g.exists()):
        log.info("  (skipped venues: tables missing)")
        return
    v, ev = pd.read_csv(f), pd.read_csv(g)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

    sc = ax[0].scatter(v["obs_dlst_c"], v["eligible_available_c"] if "eligible_available_c" in v
                       else v["eligible_available"], s=24 + 900 * v["changed"],
                       c=v["canopy"], cmap=SEQ, edgecolors="#333333", linewidths=0.5, zorder=3)
    fig.colorbar(sc, ax=ax[0], shrink=0.85, label="mean canopy along trips (%)")
    for _, row in v.iterrows():
        short = row["venue"].replace(" Los Angeles", "").replace(" Pacific Palisades", "")
        short = short.replace(" Recreation Area", "").replace(" Inglewood", "").replace(" Pasadena", "")
        ax[0].annotate(short, (row["obs_dlst_c"], row["eligible_available"]),
                       fontsize=6.2, xytext=(4, 3), textcoords="offset points")
    ax[0].axvline(0, color="#888888", lw=1, ls=":")
    ax[0].set_xlabel("observed June–July LST anomaly at the venue (°C)")
    ax[0].set_ylabel("cooling reachable within the detour cap (°C)")
    ax[0].set_title("(a) the hottest venues are not where routing helps\n"
                    "(bubble size = share of trips rerouted)", fontsize=9.5)

    b = ev.groupby(pd.cut(ev["mean_canopy_100m"], [0, 3, 6, 12, 25, 100]), observed=True).agg(
        n=("pair", "size"), avail=("best_available_drop_c", "mean"),
        elig=("best_eligible_drop_c", "mean"), changed=("changed", "mean"))
    x = np.arange(len(b))
    ax[1].bar(x - 0.2, b["avail"], width=0.4, color=C[0], label="before the detour cap")
    ax[1].bar(x + 0.2, b["elig"], width=0.4, color=C[2], label="after the cap")
    for i, (n, ch) in enumerate(zip(b["n"], b["changed"])):
        ax[1].annotate(f"n={n}\n{100 * ch:.0f}% rerouted", (i, 0.02), ha="center",
                       fontsize=6.4, color="#333333")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"{iv.left:g}–{iv.right:g}" for iv in b.index], fontsize=8)
    ax[1].set_xlabel("neighbourhood canopy at the origin (%)")
    ax[1].set_ylabel("available cooling (°C)")
    ax[1].set_title("(b) what the cap removes, by how leafy the origin is", fontsize=9.5)
    ax[1].legend(fontsize=7.5)
    save(fig, out, "venues.png")


def fig_per_date(tables, out):
    """Per-date route-ranking skill against the ceiling a date-blind model cannot pass."""
    need = ["per_date_benchmark_by_date.csv", "date_ceiling.csv", "date_ceiling_summary.csv"]
    if not all((tables / f).exists() for f in need):
        log.info("  (skipped per_date: run scripts.date_aware first)")
        return
    bd = pd.read_csv(tables / "per_date_benchmark_by_date.csv")
    dc = pd.read_csv(tables / "date_ceiling.csv")
    ceil = pd.read_csv(tables / "date_ceiling_summary.csv")["ceiling_top1_pct"].iloc[0]

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))
    piv = bd.pivot(index="date", columns="variant", values="top1_pct")
    x = np.arange(len(piv))
    for i, col in enumerate(piv.columns):
        ax[0].plot(x, piv[col], "o-", color=C[i], lw=1.4, ms=4, label=col)
    ax[0].axhline(ceil, color=C[1], ls="--", lw=1.4,
                  label=f"date-blind ceiling {ceil:.0f}%")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([d[5:] for d in piv.index], rotation=60, fontsize=7)
    ax[0].set_ylabel("same coolest route as the satellite (%)")
    ax[0].set_title("(a) skill swings by date, and the ceiling is unreachable", fontsize=9.5)
    ax[0].legend(fontsize=6.6, loc="lower left")

    # what separates a good day from a bad one is the overpass time, not the day's contrast
    # (r = +0.56 against hour, +0.18 against the observed spread)
    if "overpass_hour" in dc:
        ax[1].scatter(dc["overpass_hour"], dc["pairwise_acc"], s=40, c=C[0], zorder=3)
        for _, r in dc.iterrows():
            ax[1].annotate(r["local_date"][5:], (r["overpass_hour"], r["pairwise_acc"]),
                           fontsize=6.2, xytext=(4, 2), textcoords="offset points")
        ax[1].set_xlabel("local hour of the overpass")
        ax[1].set_title("(b) morning scenes are the hard ones", fontsize=9.5)
    else:
        ax[1].scatter(dc["obs_spread_c"], dc["pairwise_acc"], s=40, c=C[0], zorder=3)
        ax[1].set_xlabel("observed candidate spread that day (°C)")
        ax[1].set_title("(b) day-to-day difficulty", fontsize=9.5)
    ax[1].axhline(50, color="#888888", ls=":", lw=1)
    ax[1].set_ylabel("pairwise ordering agreement (%)")

    piv2 = bd.pivot(index="date", columns="variant", values="pairwise_acc_pct")
    base = "static baseline"
    others = [c for c in piv2.columns if c != base]
    w = 0.8 / max(1, len(others))
    for i, col in enumerate(others):
        ax[2].bar(x + i * w - 0.4 + w / 2, piv2[col] - piv2[base], width=w,
                  color=C[i + 1], label=f"{col} − static")
    ax[2].axhline(0, color="#333333", lw=1)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([d[5:] for d in piv2.index], rotation=60, fontsize=7)
    ax[2].set_ylabel("change in pairwise agreement (pts)")
    ax[2].set_title("(c) date-aware variants buy nothing consistent", fontsize=9.5)
    ax[2].legend(fontsize=6.6)
    save(fig, out, "per_date.png")


def fig_observed_vs_predicted(tables, out):
    """Model-ranked routes against satellite-ranked routes, per pair and scene."""
    f = tables / "observed_vs_predicted.csv"
    if not f.exists():
        log.info("  (skipped observed_vs_predicted: table missing)")
        return
    ev = pd.read_csv(f)
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.7))

    c = ev["corr_pearson"].dropna()
    ax[0].hist(c, bins=np.arange(-1, 1.05, 0.1), color=C[0], alpha=0.85)
    ax[0].axvline(c.median(), color=C[1], lw=1.6,
                  label=f"median {c.median():.2f}")
    ax[0].axvline(0, color="#777777", lw=1, ls=":")
    ax[0].set_xlabel("correlation across candidates, predicted vs observed")
    ax[0].set_ylabel("pair-scenes")
    ax[0].set_title("(a) do the two agree on the ordering?")
    ax[0].legend(fontsize=7)

    ax[1].scatter(ev["obs_drop_available_c"], ev["obs_drop_of_model_pick_c"], s=9,
                  alpha=0.35, color=C[0], edgecolors="none")
    lim = np.nanpercentile(ev["obs_drop_available_c"], 99.5)
    ax[1].plot([0, lim], [0, lim], color=C[1], lw=1.2, ls="--", label="captures all of it")
    ax[1].set_xlim(-0.05, lim)
    ax[1].set_ylim(-lim * 0.35, lim)
    ax[1].set_xlabel("observed cooling available (°C)")
    ax[1].set_ylabel("observed cooling of the model's pick (°C)")
    share = ev["obs_drop_of_model_pick_c"].sum() / ev["obs_drop_available_c"].sum()
    ax[1].set_title(f"(b) {100 * share:.0f} % of available cooling captured")
    ax[1].legend(fontsize=7, loc="upper left")

    g = ev.groupby("n_candidates").agg(top1=("top1_agree", "mean"),
                                       pw=("pairwise_acc", "mean"), n=("pair", "size"))
    g = g[g["n"] >= 20]
    x = np.arange(len(g))
    ax[2].bar(x - 0.2, 100 * g["top1"], width=0.4, color=C[0], label="same coolest route")
    ax[2].bar(x + 0.2, 100 * g["pw"], width=0.4, color=C[2], label="pairwise ordering")
    ax[2].plot(x - 0.2, 100 / g.index.to_numpy(), "k_", ms=14, label="chance (top-1)")
    ax[2].axhline(50, color="#777777", lw=1, ls=":")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([f"{i}\n(n={int(v)})" for i, v in zip(g.index, g["n"])], fontsize=7.5)
    ax[2].set_xlabel("candidates compared")
    ax[2].set_ylabel("agreement (%)")
    ax[2].set_title("(c) agreement by candidate-set size")
    ax[2].legend(fontsize=7)
    save(fig, out, "observed_vs_predicted.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", nargs="*", default=None,
                    help="figure function suffixes to run, e.g. --only pipeline multiobjective")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    out = cfg.path("reports", "figures_dir")
    tables = cfg.path("reports", "tables_dir")
    out.mkdir(parents=True, exist_ok=True)
    # figures that need neither the training table nor the model
    cheap = {"pipeline": lambda: fig_pipeline(out),
             "multiobjective": lambda: fig_multiobjective(tables, out),
             "observed_vs_predicted": lambda: fig_observed_vs_predicted(tables, out),
             "venues": lambda: fig_venues(tables, out),
             "venue_multiobjective": lambda: fig_venue_multiobjective(tables, out),
             "per_date": lambda: fig_per_date(tables, out)}
    if args.only and set(args.only) <= set(cheap):
        for name in args.only:
            cheap[name]()
        print(f"\nFigures -> {out}")
        return

    df = pd.read_csv(cfg.path("data", "dataset_csv"))
    features = [f for f in features_for(cfg) if f in df.columns]
    log.info("Figures from %d rows -> %s", len(df), out)

    todo = {
        "lst_distribution": lambda: fig_lst_distribution(df, out),
        "scene_means": lambda: fig_scene_means(df, out),
        "variance_decomposition": lambda: fig_variance_decomposition(df, out),
        "landcover_scatter": lambda: fig_landcover_scatter(df, out),
        "correlation": lambda: fig_correlation(df, features, out),
        "boxplots": lambda: fig_boxplots(df, features, out),
        "scene_maps": lambda: fig_scene_maps(df, out),
        "predicted_map": lambda: fig_predicted_map(df, cfg, out),
        "actual_vs_predicted": lambda: fig_actual_vs_predicted(df, cfg, out),
        "model_comparison": lambda: fig_model_comparison(tables, out),
        "importance": lambda: fig_importance(tables, out),
        "robustness": lambda: fig_robustness(tables, out),
        "route_examples": lambda: fig_route_examples(cfg, out),
        **cheap,
    }
    for name, fn in todo.items():
        if args.only is None or name in args.only:
            fn()
    print(f"\nFigures -> {out}")


if __name__ == "__main__":
    main()
