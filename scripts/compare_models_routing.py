"""Does the 20-feature model change which route is recommended?

    python -m scripts.evaluate_routes --provider freeroute --pairs 60 --offline --model v2
    python -m scripts.evaluate_routes --provider freeroute --cross --pairs 20 --offline --model v2
    python -m scripts.compare_models_routing

Reads the base-model tables (route_eval*.csv, route_ranked*.csv) and their _v2 twins, both
scored on the same cached candidates with the same weights and fixed scales, and writes
reports/tables/route_model_comparison.csv: per design and canopy stratum, how often each
model leaves the shortest route, its mean predicted cooling and detour, and how often the
two models recommend the same candidate.
"""
import pandas as pd

from shadewalk.config import load_config


def _chosen(ranked: pd.DataFrame) -> pd.Series:
    c = ranked[ranked["status"] == "chosen"]
    return c.set_index(["pair", "hour"])["route"]


def compare(tables, design: str) -> pd.DataFrame:
    sfx = "" if design == "stratified" else f"_{design}"
    ev = {m: pd.read_csv(tables / f"route_eval{sfx}{s}.csv") for m, s in (("base", ""), ("v2", "_v2"))}
    pick = {m: _chosen(pd.read_csv(tables / f"route_ranked{sfx}{s}.csv")) for m, s in (("base", ""), ("v2", "_v2"))}
    same = (pick["base"] == pick["v2"].reindex(pick["base"].index)).rename("same")
    rows = []
    groups = [("all", None)] + ([(s, s) for s in ("low", "mid", "high")] if design == "stratified" else [])
    for label, stratum in groups:
        row = {"design": design, "stratum": label}
        for m, e in ev.items():
            e = e if stratum is None else e[e["stratum"] == stratum]
            row[f"{m}_rerouted_pct"] = round(100 * e["changed"].mean(), 1)
            row[f"{m}_cooling_c"] = round(e["mean_drop_c"].mean(), 3)
            row[f"{m}_detour_pct"] = round(e["detour_pct"].mean(), 1)
            row["n"] = len(e)
        idx = ev["base"] if stratum is None else ev["base"][ev["base"]["stratum"] == stratum]
        keys = pd.MultiIndex.from_frame(idx[["pair", "hour"]])
        row["same_route_pct"] = round(100 * same.reindex(keys).mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    tables = cfg.path("reports", "tables_dir")
    out = pd.concat([compare(tables, d) for d in ("stratified", "cross")], ignore_index=True)
    out.to_csv(tables / "route_model_comparison.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
