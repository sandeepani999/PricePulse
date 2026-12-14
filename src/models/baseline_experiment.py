"""PricePulse baseline experiment: does a price-history model beat naive forecasts?
Task: weekly mean WHOLESALE price at Dambulla, h weeks ahead (origin = end of week t,
target = mean of week t+h), for h in 1, 2, 4 (2 = primary). Two chronological folds, 6-month embargo, fixed hyperparameters,
training restricted to observed (not forward-filled) targets.
Run from repo root:  python -m src.models.baseline_experiment [--horizons 1 2 4]
"""
import argparse
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.data.load import load_raw, weekly_series
from src.features.build import build_features
from src.evaluation.stats import ape, ae, dm_test, dm_test_bartlett, holm

HORIZONS = (1, 2, 4)
CORE = ["Beans", "Brinjal", "Cabbage", "Carrot", "Pumpkin", "Snake gourd", "Tomato",
        "Potato (Local)", "Big Onion (Imp)"]
FOLDS = [("2022-12-31", "2023-07-01", "2024-06-30"),
         ("2023-12-31", "2024-07-01", "2026-02-22")]

def run(H):
    w, obs = weekly_series(load_raw(), CORE)
    A, FEATS = build_features(w, obs, CORE, H)
    md = [f"# Baseline experiment results: {H} week(s) ahead", "", __doc__.strip(), ""]
    summary = []
    per_veg = []
    for tr_end, te_start, te_end in FOLDS:
        tr = A[(A.target_date <= tr_end) & A.y_observed]   # train only on observed targets
        te = A[(A.index >= te_start) & (A.index <= te_end) & A.y_observed].copy()
        assert tr.target_date.max() < pd.Timestamp(te_start), "embargo violated"
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0,
                                          categorical_features=[FEATS.index("item")]).fit(tr[FEATS], tr.y)
        te["p_gb"], te["p_naive"], te["p_snaive"] = m.predict(te[FEATS]), te.lag0, te.lag_yr.fillna(te.lag0)
        for k in ("naive", "snaive", "gb"):
            te[f"ape_{k}"], te[f"ae_{k}"] = ape(te.y, te[f"p_{k}"]), ae(te.y, te[f"p_{k}"])
        md += [f"## Test origins {te_start} to {te_end} (train targets <= {tr_end}; train n={len(tr)}, test n={len(te)})", "",
               "| Model | MAPE | MAE (Rs) |", "|---|---|---|"]
        for k, name in (("naive", "Naive (no change)"), ("snaive", "Seasonal naive"), ("gb", "Gradient boosting")):
            md.append(f"| {name} | {te[f'ape_{k}'].mean():.1f}% | {te[f'ae_{k}'].mean():.1f} |")
        summary.append(dict(horizon_weeks=H, fold=te_start, n=len(te),
                            naive_MAPE=te.ape_naive.mean(), gb_MAPE=te.ape_gb.mean(),
                            naive_MAE=te.ae_naive.mean(), gb_MAE=te.ae_gb.mean()))
        wk = te.groupby(level=0)[["ape_naive", "ape_gb", "ae_naive", "ae_gb"]].mean()
        assert len(pd.date_range(wk.index.min(), wk.index.max(), freq="W-SUN")) == len(wk), "gap in weekly DM series"
        md += ["", "Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):", "",
               "| Loss | Variance estimator | t | p |", "|---|---|---|---|"]
        for loss in ("ape", "ae"):
            t, p = dm_test(wk[f"{loss}_gb"], wk[f"{loss}_naive"], H)
            md.append(f"| {loss.upper()} | DM rectangular h-1 + HLN (primary) | {t:.2f} | {p:.3f} |")
            summary[-1][f"dm_p_{loss}"] = p
            for lag in (2, 4):
                t, p = dm_test_bartlett(wk[f"{loss}_gb"], wk[f"{loss}_naive"], lag)
                md.append(f"| {loss.upper()} | Newey-West Bartlett lag {lag} (robustness) | {t:.2f} | {p:.3f} |")
        rows = []
        for v, g in te.groupby("veg"):
            t, p = dm_test(g.ape_gb, g.ape_naive, H)
            move = np.exp(g.y - g.lag0) - 1
            rows.append(dict(vegetable=v, n=len(g), naive_MAPE=g.ape_naive.mean(), gb_MAPE=g.ape_gb.mean(),
                             dm_p=p, rise_gt10_pct=(move > .10).mean() * 100))
        pv = pd.DataFrame(rows); pv["dm_p_holm"] = holm(pv.dm_p); pv["fold"] = te_start
        per_veg.append(pv)
        md += ["", "Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):", "",
               "| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |", "|---|---|---|---|---|---|---|"]
        for r in pv.itertuples():
            md.append(f"| {r.vegetable} | {r.n} | {r.naive_MAPE:.1f}% | {r.gb_MAPE:.1f}% | {r.dm_p:.3f} | {r.dm_p_holm:.3f} | {r.rise_gt10_pct:.0f}% |")
        md.append("")
    open(f"reports/baseline_results_h{H}.md", "w").write("\n".join(md))
    pd.concat(per_veg).round(3).to_csv(f"reports/baseline_per_vegetable_h{H}.csv", index=False)
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    rows = [r for h in ap.parse_args().horizons for r in run(h)]
    t = pd.DataFrame(rows)
    t["gb_gain_pct_points"] = t.naive_MAPE - t.gb_MAPE
    md = ["# Horizon comparison: price-history gradient boosting vs naive", "",
          "| Weeks ahead | Test period from | n | Naive MAPE | GB MAPE | Gain (pp) | DM p (APE) | Naive MAE | GB MAE | DM p (abs. error) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        md.append(f"| {r.horizon_weeks} | {r.fold} | {r.n} | {r.naive_MAPE:.1f}% | {r.gb_MAPE:.1f}% | {r.gb_gain_pct_points:+.1f} | "
                  f"{r.dm_p_ape:.3f} | {r.naive_MAE:.1f} | {r.gb_MAE:.1f} | {r.dm_p_ae:.3f} |")
    open("reports/horizon_comparison.md", "w").write("\n".join(md) + "\n")
    t.round(4).to_csv("reports/horizon_comparison.csv", index=False)
    print("\n".join(md))

if __name__ == "__main__":
    main()
