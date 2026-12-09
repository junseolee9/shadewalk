"""The five figures in the final paper, drawn at their printed size.

    python -m scripts.paper_figures

Each figure is sized to the LaTeX text width (6.5 in) or to its subfigure, so that
8 pt text in matplotlib is 8 pt on the page; the paper includes them at their natural
width. Inputs are the saved tables and the training CSV; nothing is recomputed.
"""
import logging

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from shadewalk.config import load_config  # noqa: E402
from shadewalk.dataset import features_for  # noqa: E402
from scripts.make_figures import _pareto_mask  # noqa: E402

log = logging.getLogger(__name__)

TEXT_W = 6.5                    # LaTeX \textwidth, inches
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
PALE = "#b9cde6"                # dominated candidates: recessive
SEQ = LinearSegmentedColormap.from_list("blues", ["#eaf2fd", "#86b6ef", "#257de0", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("bu_gy_or", ["#0d4f9c", "#86b6ef", "#efefef",
                                                     "#f4a27a", "#b9420f"])

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "legend.frameon": False, "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
})


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    log.info("  %s", name)


# --- Figure 1: exploratory analysis (two subfigures) ---------------------------------
def fig_correlation(df, features, out):
    names = {"canopy_100m": "canopy", "impervious_100m": "impervious", "elevation_m": "elevation",
             "lat": "latitude", "lon": "longitude", "hour": "hour", "lst_c": "LST",
             "dlst_c": "ΔLST"}
    cols = [c for c in features if c in df] + ["lst_c", "dlst_c"]
    m = df[cols].corr().to_numpy()
    lab = [names.get(c, c) for c in cols]
    fig, ax = plt.subplots(figsize=(2.45, 2.3))
    im = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), lab, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), lab)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.2f}".replace("0.", ".").replace("-.", "−."),
                        ha="center", va="center", fontsize=5.6,
                        color="white" if abs(m[i, j]) > 0.55 else INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.set_label("Pearson r", fontsize=7)
    save(fig, out, "correlation_matrix.png")


def fig_landcover(df, out):
    fig, ax = plt.subplots(2, 2, figsize=(3.9, 2.75), sharex="col", sharey="row")
    for j, (col, label) in enumerate((("canopy_100m", "tree canopy within 100 m (%)"),
                                      ("impervious_100m", "impervious within 100 m (%)"))):
        for i, (ycol, ylab) in enumerate((("lst_c", "LST (°C)"), ("dlst_c", "ΔLST (°C)"))):
            a = ax[i][j]
            ok = df[[col, ycol]].dropna()
            a.hexbin(ok[col], ok[ycol], gridsize=(34, 22), cmap=SEQ, bins="log", mincnt=1,
                     linewidths=0, extent=(0, 100, ok[ycol].quantile(.002), ok[ycol].quantile(.998)))
            b = ok.groupby(pd.cut(ok[col], np.arange(0, 101, 5)), observed=False)[ycol]
            mean, n = b.mean(), b.size()
            keep = n.to_numpy() >= 200          # thin bins at the far right are noise
            centres = np.array([iv.mid for iv in mean.index])[keep]
            a.plot(centres, mean.to_numpy()[keep], color=INK, lw=1.6)
            a.text(0.97, 0.94, f"r = {ok[col].corr(ok[ycol]):+.2f}", transform=a.transAxes,
                   ha="right", va="top", fontsize=7, color=INK,
                   bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            a.grid(False)
            if i == 1:
                a.set_xlabel(label)
            if j == 0:
                a.set_ylabel(ylab)
            a.set_xlim(0, 100 if j else 80)
    ax[0][0].plot([], [], color=INK, lw=1.6, label="binned mean")
    ax[0][0].legend(loc="lower left", handlelength=1.4)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.6)
    save(fig, out, "landcover_vs_lst.png")


# --- Figure 2: routing as a multi-objective problem -----------------------------------
def fig_multiobjective(tables, out):
    parts = ["route_ranked_v2.csv", "route_ranked_cross_v2.csv"]
    r = pd.concat([pd.read_csv(tables / p).assign(source=p) for p in parts], ignore_index=True)
    r = r.dropna(subset=["mean_lst_c", "distance_m"])
    key = ["source", "pair", "hour"]
    shortest = r.sort_values("distance_m").groupby(key).head(1).set_index(key)["mean_lst_c"]
    r["drop_c"] = shortest.reindex(list(zip(*[r[k] for k in key]))).to_numpy() - r["mean_lst_c"]
    r["detour_pct"] = r.groupby(key)["distance_m"].transform(lambda d: 100 * (d / d.min() - 1))
    front = np.zeros(len(r), dtype=bool)
    for _, g in r.groupby(key):
        cost = np.column_stack([g["mean_lst_c"], g["distance_m"], -g["shade_pct"]])
        front[r.index.get_indexer(g.index)] = _pareto_mask(cost)
    r["pareto"] = front
    n_front = r.groupby(key)["pareto"].sum()
    log.info("  Pareto-optimal per trip: %.2f of %.2f", n_front.mean(), r.groupby(key).size().mean())

    fig = plt.figure(figsize=(TEXT_W, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.85], wspace=0.42)
    a0, a1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    a2 = fig.add_subplot(gs[2], polar=True)

    # (a) every candidate: cooling against detour
    xmax = 150
    other = r[(r["status"] == "ok") & ~r["pareto"]]
    par = r[(r["status"] == "ok") & r["pareto"]]
    a0.scatter(other["detour_pct"], other["drop_c"], s=7, c=PALE, lw=0, label="dominated")
    a0.scatter(par["detour_pct"], par["drop_c"], s=9, c=BLUE, lw=0, label="Pareto-optimal")
    ch = r[r["status"] == "chosen"]
    a0.scatter(ch["detour_pct"], ch["drop_c"], s=30, marker="*", c=ORANGE, lw=0.3,
               edgecolors="white", label="recommended", zorder=4)
    a0.axhline(0, color=INK2, lw=0.6)
    a0.axvline(30, color=INK2, ls=":", lw=0.9)
    a0.text(32, 4.0, "old 1.3× cap", fontsize=6.5, color=INK2, va="top",
            bbox=dict(fc="white", ec="none", pad=0.6))
    a0.set_xlim(-4, xmax)
    a0.set_ylim(-3.4, 4.1)
    off = int((r["detour_pct"] > xmax).sum())
    a0.text(0.98, 0.03, f"{off} beyond {xmax}%", transform=a0.transAxes, ha="right",
            fontsize=6.5, color=INK2)
    a0.set_xlabel("detour over shortest route (%)")
    a0.set_ylabel("predicted cooling vs shortest (°C)")
    a0.set_title("(a) all candidates")

    # (b) parallel coordinates, each axis normalised within its candidate set, 0 = best
    crit = ["mean_lst_c", "distance_m", "shade_pct"]
    trips = list(r.groupby(key))
    rng_ = np.random.default_rng(0)
    sample = [trips[i] for i in rng_.choice(len(trips), min(60, len(trips)), replace=False)]
    for _, g in sample:
        v = g[crit].to_numpy(dtype=float)
        span = v.max(0) - v.min(0)
        n = np.where(span > 1e-9, (v - v.min(0)) / np.where(span > 1e-9, span, 1), 0.5)
        n[:, 2] = 1 - n[:, 2]
        for row, st in zip(n, g["status"]):
            if st == "chosen":
                a1.plot([0, 1, 2], row, color=ORANGE, lw=1.1, alpha=0.9, zorder=3)
            else:
                a1.plot([0, 1, 2], row, color=PALE, lw=0.6, alpha=0.7, zorder=2)
    a1.set_xticks([0, 1, 2], ["temperature", "distance", "canopy"])
    a1.set_yticks([0, 0.5, 1], ["best", "", "worst"])
    a1.set_xlim(-0.1, 2.1)
    a1.grid(axis="y")
    a1.grid(axis="x", color="#bdbdbd", lw=0.8)
    a1.set_title(f"(b) {len(sample)} sampled trips")

    # (c) one trip where the recommendation moved, as a radial plot
    moved = r.groupby(key).filter(lambda g: ((g["status"] == "chosen") & (g["detour_pct"] > 0)).any())
    best = moved.loc[moved.groupby(key)["drop_c"].transform("max").idxmax()]
    g = r[(r["source"] == best["source"]) & (r["pair"] == best["pair"]) & (r["hour"] == best["hour"])]
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False)
    v = g[crit].to_numpy(dtype=float)
    span = v.max(0) - v.min(0)
    n = np.where(span > 1e-9, 1 - (v - v.min(0)) / np.where(span > 1e-9, span, 1), 0.5)
    n[:, 2] = 1 - n[:, 2]
    n = np.column_stack([n, 1 - g["detour_pct"].to_numpy() / max(1e-9, g["detour_pct"].max())])
    style = {"chosen": (ORANGE, 1.8, 0.15), "shortest": (INK, 1.3, 0.0), "ok": (PALE, 0.9, 0.0)}
    for row, st in sorted(zip(n.tolist(), g["status"]), key=lambda t: t[1] == "chosen"):
        col, lw, fa = style[st]
        vals = np.r_[row, row[0]]
        a2.plot(np.r_[ang, ang[0]], vals, color=col, lw=lw, ls="--" if st == "shortest" else "-")
        if fa:
            a2.fill(np.r_[ang, ang[0]], vals, color=col, alpha=fa)
    a2.set_xticks(ang, ["cooler", "shorter", "more\ncanopy", "less\ndetour"], fontsize=7)
    a2.set_yticks([0.5, 1.0], [])
    a2.set_ylim(0, 1.05)
    a2.tick_params(pad=1)
    a2.spines["polar"].set_color("#bdbdbd")
    a2.set_title("(c) one trip (outer = best)", pad=12)

    handles = [Line2D([], [], marker="o", ls="", color=PALE, ms=4, label="dominated candidate"),
               Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="Pareto-optimal candidate"),
               Line2D([], [], marker="*", ls="", color=ORANGE, ms=8, label="recommended route"),
               Line2D([], [], ls="--", color=INK, lw=1.2, label="shortest route")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14),
               handletextpad=0.3, columnspacing=1.4)
    save(fig, out, "multiobjective.png")


# --- Figure 3: the full spread on observed temperature --------------------------------
def fig_coolest(tables, out, ref_cap=1.3):
    ev = pd.read_csv(tables / "coolest_routes.csv")
    fr = pd.read_csv(tables / "coolest_routes_front.csv")
    wt = pd.read_csv(tables / "coolest_routes_weights.csv")
    ok = ev[ev["status"] == "ok"]
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_W, 2.25), gridspec_kw=dict(wspace=0.42))

    for _, g in fr.groupby(["mode", "pair"]):
        g = g.sort_values("detour")
        env = np.maximum.accumulate(g["cooling_c"].clip(lower=0).to_numpy())
        ax[0].step(100 * (g["detour"] - 1), env, where="post", color=BLUE, lw=0.5, alpha=0.35)
    ax[0].axvline(100 * (ref_cap - 1), color=INK2, ls=":", lw=0.9)
    ax[0].text(100 * (ref_cap - 1) + 4, 3.9, "old 1.3× cap", fontsize=6.5, color=INK2, va="top")
    ax[0].set_xlim(0, 250)
    ax[0].set_ylim(0, 4)
    ax[0].set(xlabel="detour over shortest path (%)", ylabel="observed cooling (°C)")
    ax[0].set_title("(a) cooling vs detour")

    gc, oc = ok["graph_cool_inf_c"], ok["ors_cool_inf_c"]
    m = float(np.ceil(max(gc.max(), oc.max(), 0.1)))
    ax[1].plot([0, m], [0, m], color=INK2, lw=0.8, ls="--")
    ax[1].text(m * 0.62, m * 0.70, "equal", rotation=0, fontsize=6.5, color=INK2)
    ax[1].scatter(gc, oc, s=12, c=BLUE, lw=0.4, edgecolors="white")
    ax[1].set_xlim(0, m)
    ax[1].set_ylim(0, m)
    ax[1].set(xlabel="coolest route found (°C)", ylabel="best service candidate (°C)")
    ax[1].set_title("(b) sampled vs searched")

    w0 = wt[wt["cap"] == "none"].sort_values("w_heat")
    ax[2].plot(w0["w_heat"], w0["changed_pct"], "o-", ms=3.5, color=BLUE)
    ax[2].plot(w0["w_heat"], w0["mean_detour_pct"], "s--", ms=3.2, color=ORANGE)
    last = w0.iloc[-1]
    ax[2].annotate("rerouted", (last["w_heat"], last["changed_pct"]), xytext=(6, -6),
                   textcoords="offset points", fontsize=7, color=INK, va="center")
    ax[2].annotate("detour", (last["w_heat"], last["mean_detour_pct"]), xytext=(6, 0),
                   textcoords="offset points", fontsize=7, color=INK, va="center")
    ax[2].set_xlim(0, 1.3)
    ax[2].set_xticks([0, 0.5, 1])
    ax[2].set_ylim(0, 5 + 10 * np.ceil(max(w0["changed_pct"].max(), w0["mean_detour_pct"].max()) / 10))
    ax[2].set(xlabel="heat weight w (distance weight 1 − w)", ylabel="% of trips / % detour")
    ax[2].set_title("(c) heat weight")
    fig.tight_layout(pad=0.2, w_pad=1.2)
    save(fig, out, "coolest_routes.png")


# --- Figure 4: Olympic venues ----------------------------------------------------------
def fig_venues(tables, out):
    # the run the paper reports still applied the old filters (detour cap, 1 °C minimum)
    v = pd.read_csv(tables / "venue_summary_filtered.csv")
    ev = pd.read_csv(tables / "venue_routes_filtered.csv")
    log.info("  venue heat vs reachable cooling: r = %.2f",
             v["obs_dlst_c"].corr(v["eligible_available"]))
    fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1]))

    y = v["eligible_available"]
    sc = ax[0].scatter(v["obs_dlst_c"], y, s=14 + 500 * v["changed"], c=v["canopy"], cmap=SEQ,
                       vmin=0, edgecolors=INK2, linewidths=0.5, zorder=3)
    cb = fig.colorbar(sc, ax=ax[0], fraction=0.05, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("canopy along trips (%)", fontsize=7)
    short = {"Sepulveda Basin Recreation Area Los Angeles": "Sepulveda Basin",
             "Rose Bowl Pasadena": "Rose Bowl", "Dodger Stadium Los Angeles": "Dodger Stadium",
             "Pauley Pavilion Los Angeles": "Pauley Pavilion",
             "Drake Stadium UCLA Los Angeles": "Drake Stadium (UCLA)",
             "Riviera Country Club Pacific Palisades": "Riviera CC",
             "Santa Monica Beach": "Santa Monica Beach"}
    offs = {"Sepulveda Basin": (0, -11, "center"), "Rose Bowl": (0, 7, "center"),
            "Dodger Stadium": (-7, -2, "right"), "Pauley Pavilion": (8, -2, "left"),
            "Drake Stadium (UCLA)": (7, 0, "left"), "Riviera CC": (0, 7, "center"),
            "Santa Monica Beach": (6, -10, "left")}
    for _, row in v.iterrows():
        name = short.get(row["venue"])
        if name:
            dx, dy, ha = offs[name]
            ax[0].annotate(name, (row["obs_dlst_c"], row["eligible_available"]), xytext=(dx, dy),
                           textcoords="offset points", fontsize=6.5, ha=ha, color=INK)
    ax[0].axvline(0, color=INK2, lw=0.7, ls=":")
    ax[0].set_xlabel("observed venue anomaly, June–July (°C)")
    ax[0].set_ylabel("cooling reachable within cap (°C)")
    ax[0].set_ylim(0, y.max() * 1.25)
    ax[0].set_xlim(-10, 7.5)
    ax[0].set_title("(a) venue heat vs reachable cooling")

    b = ev.groupby(pd.cut(ev["mean_canopy_100m"], [0, 3, 6, 12, 25, 100]), observed=True).agg(
        n=("pair", "size"), avail=("best_available_drop_c", "mean"),
        elig=("best_eligible_drop_c", "mean"), changed=("changed", "mean"))
    x = np.arange(len(b))
    ax[1].bar(x - 0.19, b["avail"], width=0.36, color=BLUE, label="any detour")
    ax[1].bar(x + 0.19, b["elig"], width=0.36, color=ORANGE, label="within the 1.3× cap")
    for i, (ch, h) in enumerate(zip(b["changed"], np.maximum(b["avail"], b["elig"]))):
        ax[1].text(i, h + 0.03, f"{100 * ch:.0f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax[1].set_xticks(x, [f"{iv.left:g}–{iv.right:g}\n(n={n})" for iv, n in zip(b.index, b["n"])])
    ax[1].set_ylim(0, float(np.maximum(b["avail"], b["elig"]).max()) * 1.3)
    ax[1].set_xlabel("canopy at the trip's origin (%)")
    ax[1].set_ylabel("available cooling (°C)")
    ax[1].set_title("(b) cooling by origin canopy")
    ax[1].legend(loc="upper left")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    save(fig, out, "venues.png")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    out = cfg.path("reports", "figures_dir") / "paper"
    out.mkdir(parents=True, exist_ok=True)
    tables = cfg.path("reports", "tables_dir")
    df = pd.read_csv(cfg.path("data", "dataset_csv"))
    features = [f for f in features_for(cfg) if f in df.columns]
    # Figure 1 is NOT redrawn here: training.csv now holds the later canopy raster, while the
    # paper's Table 1 and EDA text (r = -0.487) come from the earlier build behind that figure.
    if "--eda" in __import__("sys").argv:
        fig_correlation(df, features, out)
        fig_landcover(df, out)
    fig_multiobjective(tables, out)
    fig_coolest(tables, out)
    fig_venues(tables, out)
    print(f"Figures -> {out}")


if __name__ == "__main__":
    main()
