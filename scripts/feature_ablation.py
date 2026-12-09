"""Feature-group ablation on the strict (spatial + temporal) split.

    python -m scripts.feature_ablation          # -> results/feature_ablation.csv / .md

Same protocol as scripts.experiments / scripts.robustness: the granule-stratified
`grid_rows` subsample, `iter_folds(..., "spatial_temporal")` with the configured seed and
3 folds, and the dLST target. The random forest uses the *shipped* hyperparameters
(model.n_estimators / max_depth / min_samples_leaf / max_features).

Per configuration and model:
  strict R2 (mean, std over folds), RMSE, MAE
  median within-scene Spearman and mean pairwise accuracy on the held-out folds
  leave-one-date-out R2 (mean over dates)
  random-split R2 (only to flag features that help a leaky split but not the strict one)
"""
import argparse
import logging
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from scripts.robustness import subsample
from shadewalk.config import PROJECT_ROOT, load_config
from shadewalk.feature_groups import GROUP_COLUMNS, LOCATION, columns_for
from shadewalk.model import N_JOBS, _scores, iter_folds, model_factories

log = logging.getLogger(__name__)
TARGET = "dlst_c"
EXTRA = ["airtemp", "canopy_hr", "landcover", "buildings", "solar"]   # "all groups" = these five
SINGLE = EXTRA + ["airtemp_x", "terrain"]                            # each tested alone on top of base


def fingerprint(df, cols, cfg) -> str:
    """Identity of one ablation cell's inputs: the subsample's values for these columns
    (plus keys and target) and every setting that changes the result. `--reuse` only
    keeps a row whose fingerprint still matches, so stale rows are recomputed."""
    import hashlib
    import json
    m = cfg["model"]
    settings = {k: m.get(k) for k in ("n_estimators", "min_samples_leaf", "max_depth", "max_features",
                                      "grid_rows", "block_size_deg", "n_folds")}
    settings["seed"] = cfg["preprocess"]["random_seed"]
    settings["urban_min_impervious"] = (cfg.get("features") or {}).get("urban_min_impervious", 20)
    data = pd.util.hash_pandas_object(df[["granule", "date", "lat", "lon", TARGET, *cols]], index=False)
    h = hashlib.sha1(data.to_numpy().tobytes())
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def configurations():
    """(name, groups, columns dropped)."""
    out = [("base", ["base"], ())]
    out += [(f"base + {g}", ["base", g], ()) for g in SINGLE]
    out += [("base + buildings + airtemp_x", ["base", "buildings", "airtemp_x"], ()),
            ("base + buildings + airtemp_x + terrain", ["base", "buildings", "airtemp_x", "terrain"], ())]
    out += [("base + solar - hour", ["base", "solar"], ("hour",)),
            # the three groups that vary *within* a scene, without the scene-level weather/sun
            ("base + spatial groups", ["base", "canopy_hr", "landcover", "buildings"], ()),
            ("all groups", ["base", *EXTRA], ()),
            ("all groups - lat/lon", ["base", *EXTRA], tuple(LOCATION))]
    return out


def shipped_rf(cfg):
    m, seed = cfg["model"], cfg["preprocess"]["random_seed"]
    return lambda: RandomForestRegressor(
        n_estimators=m["n_estimators"], min_samples_leaf=m["min_samples_leaf"],
        max_depth=m.get("max_depth"), max_features=m["max_features"], n_jobs=N_JOBS, random_state=seed)


def ranking(sub: pd.DataFrame, pred: np.ndarray, rng) -> list:
    """Per held-out scene: Spearman and pairwise accuracy (as scripts.robustness.ranking_check)."""
    sub = sub.assign(pred=pred)
    rows = []
    for _, s in sub.groupby("granule"):
        if len(s) < 100:
            continue
        p, y = s["pred"].to_numpy(), s[TARGET].to_numpy()
        a, b = rng.integers(0, len(s), 20000), rng.integers(0, len(s), 20000)
        ok = a != b
        rows.append((stats.spearmanr(p, y).statistic,
                     (np.sign(p[a[ok]] - p[b[ok]]) == np.sign(y[a[ok]] - y[b[ok]])).mean()))
    return rows


def urban_mask(df, cfg) -> np.ndarray:
    """Label-free 'urban' flag for the diagnostic: NLCD impervious within 100 m at or above
    `features.urban_min_impervious` (default 20 %, about NLCD's developed threshold)."""
    t = (cfg.get("features") or {}).get("urban_min_impervious", 20)
    return (df["impervious_100m"] >= t).to_numpy()


def evaluate(make, df, cols, cfg):
    """Strict-split scores on all held-out rows, plus the same predictions re-scored on the
    urban held-out rows only (models are trained exactly as for the main numbers)."""
    folds, rank, u_folds, u_rank = [], [], [], []
    rng, u_rng = np.random.default_rng(0), np.random.default_rng(0)
    urban = urban_mask(df, cfg)
    for tr, te in iter_folds(df, "spatial_temporal", cfg, 3):
        mdl = make().fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
        p = mdl.predict(df.iloc[te][cols])
        folds.append(_scores(df.iloc[te][TARGET], p))
        rank += ranking(df.iloc[te], p, rng)
        u = urban[te]
        if u.sum() > 50:
            u_folds.append(_scores(df.iloc[te][TARGET][u], p[u]))
            u_rank += ranking(df.iloc[te][u], p[u], u_rng)
    lodo = []
    for d in sorted(df["date"].unique()):
        te = df["date"].to_numpy() == d
        if te.sum() < 200 or (~te).sum() < 1000:
            continue
        mdl = make().fit(df.loc[~te, cols], df.loc[~te, TARGET])
        lodo.append(_scores(df.loc[te, TARGET], mdl.predict(df.loc[te, cols]))["r2"])
    rnd = []
    for tr, te in iter_folds(df, "random", cfg, 3):
        mdl = make().fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
        rnd.append(_scores(df.iloc[te][TARGET], mdl.predict(df.iloc[te][cols]))["r2"])
    f = pd.DataFrame(folds)
    return {"strict_r2_mean": f["r2"].mean(), "strict_r2_std": f["r2"].std(ddof=0),
            "rmse_c": f["rmse_c"].mean(), "mae_c": f["mae_c"].mean(),
            "spearman_median": float(np.median([r[0] for r in rank])),
            "pairwise_acc": float(np.mean([r[1] for r in rank])),
            "n_scenes": len(rank), "lodo_r2_mean": float(np.mean(lodo)), "n_dates": len(lodo),
            "random_r2_mean": float(np.mean(rnd)),
            "urban_r2_mean": float(np.mean([f["r2"] for f in u_folds])) if u_folds else np.nan,
            "urban_spearman_median": float(np.median([r[0] for r in u_rank])) if u_rank else np.nan,
            "urban_pairwise_acc": float(np.mean([r[1] for r in u_rank])) if u_rank else np.nan,
            "urban_n_scenes": len(u_rank)}


def flagged(r, b) -> bool:
    """Helps a leaky (random) split but not the strict one: likely recognising seen scenes."""
    d_rand, d_str = r.random_r2_mean - b.random_r2_mean, r.strict_r2_mean - b.strict_r2_mean
    return d_rand > 0.02 and d_str < d_rand / 3


def pick_best(rf: pd.DataFrame) -> str:
    """Highest strict pairwise accuracy among configurations that are not leakage-flagged
    and do not lower strict R2 by more than 0.005; base if none qualifies."""
    b = rf.loc["base"]
    ok = [c for c, r in rf.iterrows()
          if not flagged(r, b) and r.strict_r2_mean >= b.strict_r2_mean - 0.005]
    return rf.loc[ok].sort_values(["pairwise_acc", "strict_r2_mean"], ascending=False).index[0]


def paired_scene_test(df, cols_a, cols_b, cfg, make, n_boot=10000):
    """Per held-out scene pairwise accuracy of model B minus model A, with the *same* pixel
    pairs for both, and a bootstrap 95 % interval over scenes. Tells whether a few tenths of
    a point are signal or noise."""
    preds = {}
    for key, cols in (("a", cols_a), ("b", cols_b)):
        p = np.full(len(df), np.nan)
        for tr, te in iter_folds(df, "spatial_temporal", cfg, 3):
            p[te] = make().fit(df.iloc[tr][cols], df.iloc[tr][TARGET]).predict(df.iloc[te][cols])
        preds[key] = p
    d = df.assign(pa=preds["a"], pb=preds["b"]).dropna(subset=["pa"])
    rng = np.random.default_rng(0)
    diffs = []
    for _, s in d.groupby("granule"):
        if len(s) < 100:
            continue
        i, j = rng.integers(0, len(s), 20000), rng.integers(0, len(s), 20000)
        ok = i != j
        y = s[TARGET].to_numpy()
        acc = lambda p: (np.sign(p[i[ok]] - p[j[ok]]) == np.sign(y[i[ok]] - y[j[ok]])).mean()
        diffs.append(acc(s["pb"].to_numpy()) - acc(s["pa"].to_numpy()))
    diffs = np.array(diffs)
    boot = rng.choice(diffs, (n_boot, len(diffs))).mean(1)
    return {"mean_pp": 100 * diffs.mean(), "ci_lo_pp": 100 * np.percentile(boot, 2.5),
            "ci_hi_pp": 100 * np.percentile(boot, 97.5), "scenes_better": int((diffs > 0).sum()),
            "n_scenes": len(diffs)}


def held_out_importance(df, cols, cfg, make):
    """Permutation importance on each strict-split held-out fold, averaged over folds."""
    seed = cfg["preprocess"]["random_seed"]
    imp = []
    for tr, te in iter_folds(df, "spatial_temporal", cfg, 3):
        mdl = make().fit(df.iloc[tr][cols], df.iloc[tr][TARGET])
        r = permutation_importance(mdl, df.iloc[te][cols], df.iloc[te][TARGET],
                                   n_repeats=5, random_state=seed, n_jobs=N_JOBS)
        imp.append(r.importances_mean)
    imp = np.array(imp)
    return (pd.DataFrame({"feature": cols, "perm_importance_mean": imp.mean(0), "fold_std": imp.std(0)})
              .sort_values("perm_importance_mean", ascending=False).round(4))


def write_markdown(res: pd.DataFrame, imp: pd.DataFrame, best: str, stats_path, n_rows, path,
                   urban_t=20, urban_share=float("nan"), paired=None):
    rf = res[res.model == "RandomForest"].set_index("config")
    lin = res[res.model == "Linear"].set_index("config")
    b = rf.loc["base"]
    L = ["# Feature-group ablation (strict split)", "",
         f"Protocol: `scripts/feature_ablation.py`. {n_rows:,}-row granule-stratified subsample of the rebuilt "
         "`training.csv`, 3-fold spatial (0.05° blocks) + temporal (held-out dates) split, target ΔLST, "
         "seed from `config.yaml`. RF = shipped hyperparameters (100 trees, max_depth 20, "
         "min_samples_leaf 50, max_features 0.6). Pairwise accuracy and Spearman are computed within "
         "each held-out scene; LODO = leave-one-date-out mean R².", "",
         "**Baseline note.** The NLCD canopy raster could not be re-obtained in the exact release used for "
         "the preliminary report, so the base row here (not the report's 0.348 / 72.7 %) is the reference "
         "for every comparison below. ECOSTRESS inputs reproduce the report exactly.", "",
         "## Random forest", "",
         "| configuration | strict R² | RMSE °C | MAE °C | median Spearman | pairwise acc | Δ pairwise vs base | LODO R² | random-split R² |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, r in rf.iterrows():
        L.append(f"| {c} | {r.strict_r2_mean:.3f} ± {r.strict_r2_std:.3f} | {r.rmse_c:.2f} | {r.mae_c:.2f} | "
                 f"{r.spearman_median:.3f} | {100 * r.pairwise_acc:.1f} % | "
                 f"{100 * (r.pairwise_acc - b.pairwise_acc):+.1f} pp | {r.lodo_r2_mean:.3f} | {r.random_r2_mean:.3f} |")
    L += ["", "## Linear regression", "",
          "| configuration | strict R² | RMSE °C | median Spearman | pairwise acc | LODO R² |", "|---|---|---|---|---|---|"]
    for c, r in lin.iterrows():
        L.append(f"| {c} | {r.strict_r2_mean:.3f} ± {r.strict_r2_std:.3f} | {r.rmse_c:.2f} | "
                 f"{r.spearman_median:.3f} | {100 * r.pairwise_acc:.1f} % | {r.lodo_r2_mean:.3f} |")

    t = urban_t
    L += ["", f"## Urban-only diagnostic (held-out rows with NLCD impervious_100m ≥ {t} %)", "",
          f"Same models and folds as above; predictions re-scored on the {urban_share:.0%} of rows that are "
          "urban, since routes run through the city while about half the training pixels are in the "
          "San Gabriel Mountains. Scenes need ≥ 100 urban held-out pixels to count. Diagnostic only; "
          "the official numbers are the tables above.", "",
          "| configuration | model | urban R² | urban median Spearman | urban pairwise acc | Δ pairwise vs base | scenes |",
          "|---|---|---|---|---|---|---|"]
    for mname, tab in (("RF", rf), ("Linear", lin)):
        ub = tab.loc["base"]
        for c, r in tab.iterrows():
            L.append(f"| {c} | {mname} | {r.urban_r2_mean:.3f} | {r.urban_spearman_median:.3f} | "
                     f"{100 * r.urban_pairwise_acc:.1f} % | {100 * (r.urban_pairwise_acc - ub.urban_pairwise_acc):+.1f} pp | "
                     f"{int(r.urban_n_scenes)} |")

    L += ["", "## Which groups improved strict-split pairwise accuracy (RF, one group added to base)", "",
          "Exact deltas (pp = percentage points). A gain only counts as an improvement if it is at least "
          "0.2 pp, does not lower strict R², and the group is not leakage-flagged (next section).", ""]
    for g in SINGLE:
        r = rf.loc[f"base + {g}"]
        d_pw, d_r2 = 100 * (r.pairwise_acc - b.pairwise_acc), r.strict_r2_mean - b.strict_r2_mean
        if flagged(r, b):
            verdict = "leakage-flagged (helps the random split, hurts the strict one)"
        elif d_pw >= 0.2 and d_r2 >= -0.005:
            verdict = "improved"
        elif d_pw <= -0.2:
            verdict = "hurt"
        else:
            verdict = "no material change"
        d_u = 100 * (r.urban_pairwise_acc - b.urban_pairwise_acc)
        L.append(f"- **{g}**: {verdict} — pairwise {d_pw:+.2f} pp, strict R² {d_r2:+.3f}, "
                 f"urban-only pairwise {d_u:+.2f} pp")
    if paired is not None:
        p = paired
        L += ["", f"**Is the best configuration's gain real?** Paired per-scene test of **{best}** vs base "
              f"(same held-out pixel pairs for both models): mean {p['mean_pp']:+.2f} pp, bootstrap 95 % CI "
              f"[{p['ci_lo_pp']:+.2f}, {p['ci_hi_pp']:+.2f}] pp; better in {p['scenes_better']} of "
              f"{p['n_scenes']} scenes. "
              + ("The interval includes zero, so the gain is not distinguishable from noise."
                 if p["ci_lo_pp"] <= 0 <= p["ci_hi_pp"] else "The interval excludes zero.")]

    L += ["", "## Leakage / overfitting flags", "",
          "A configuration is flagged when it raises random-split R² by more than 0.02 over base while "
          "raising strict R² by less than a third of that: it is then helping the model recognise "
          "scenes it has already seen, not generalise.", ""]
    any_flag = False
    for c, r in rf.iterrows():
        if c != "base" and flagged(r, b):
            any_flag = True
            L.append(f"- **{c}**: random-split R² {r.random_r2_mean - b.random_r2_mean:+.3f} but strict R² "
                     f"{r.strict_r2_mean - b.strict_r2_mean:+.3f}, fold std {r.strict_r2_std:.3f} "
                     f"(base {b.strict_r2_std:.3f})")
    if not any_flag:
        L.append("- none")
    hurt = [c for c, r in rf.iterrows() if c != "base" and r.pairwise_acc < b.pairwise_acc - 0.002]
    L += ["", "Configurations that lowered RF pairwise accuracy: " + (", ".join(hurt) if hurt else "none") + "."]

    L += ["", f"## Permutation importance — {best} (RF, held-out strict folds)", "",
          "Mean drop in R² when a column is shuffled, averaged over the 3 held-out folds.", "",
          "| feature | importance | fold std |", "|---|---|---|"]
    for _, r in imp.iterrows():
        L.append(f"| {r.feature} | {r.perm_importance_mean:.4f} | {r.fold_std:.4f} |")
    L += ["", f"Per-feature NaN rate, range and correlation with ΔLST: `{stats_path}`."]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--reuse", action="store_true",
                    help="keep rows already in results/feature_ablation.csv; only run missing configurations")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    seed = cfg["preprocess"]["random_seed"]

    full = pd.read_csv(cfg.path("features", "augmented_csv"))
    df = subsample(full, cfg["model"].get("grid_rows", 60000), seed)
    log.info("ablation on %d of %d rows (%d granules, %d dates)",
             len(df), len(full), df["granule"].nunique(), df["date"].nunique())

    makers = {"Linear": model_factories(cfg)["Linear"], "RandomForest": shipped_rf(cfg)}
    out = PROJECT_ROOT / "results"
    prev = pd.read_csv(out / "feature_ablation.csv") if args.reuse and (out / "feature_ablation.csv").exists() else None
    rows = []
    for name, groups, drop in configurations():
        cols = columns_for(cfg, groups, drop)
        fp = fingerprint(df, cols, cfg)
        for mname, make in makers.items():
            if prev is not None and "fingerprint" in prev.columns:
                hit = prev[(prev.config == name) & (prev.model == mname) & (prev.fingerprint == fp)]
                if len(hit):
                    rows.append(hit.iloc[0].to_dict())
                    continue
            t0 = time.time()
            r = evaluate(make, df, cols, cfg)
            rows.append({"config": name, "model": mname, "n_features": len(cols), **r,
                         "seconds": round(time.time() - t0, 1), "features": " ".join(cols),
                         "fingerprint": fp})
            log.info("  %-22s %-12s strict R2 %.3f | pairwise %.3f | LODO %.3f",
                     name, mname, r["strict_r2_mean"], r["pairwise_acc"], r["lodo_r2_mean"])
    res = pd.DataFrame(rows)
    out.mkdir(exist_ok=True)
    res.round(4).to_csv(out / "feature_ablation.csv", index=False)

    rf = res[res.model == "RandomForest"].set_index("config")
    best = pick_best(rf)
    best_cols = rf.loc[best, "features"].split()
    log.info("best non-leaky configuration: %s", best)
    imp = held_out_importance(df, best_cols, cfg, makers["RandomForest"])
    imp.to_csv(out / "feature_importance_best.csv", index=False)
    paired = None
    if best != "base":
        paired = paired_scene_test(df, rf.loc["base", "features"].split(), best_cols, cfg, makers["RandomForest"])
        log.info("paired test %s vs base: %s", best, paired)
    write_markdown(res, imp, best, "results/feature_stats.csv", len(df), out / "feature_ablation.md",
                   urban_t=cfg["features"].get("urban_min_impervious", 20), urban_share=urban_mask(df, cfg).mean(),
                   paired=paired)
    print((out / "feature_ablation.md").read_text())


if __name__ == "__main__":
    main()
