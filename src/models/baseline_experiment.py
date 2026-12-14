"""PricePulse baseline experiment: does a price-history model beat naive forecasts?
Task: weekly mean WHOLESALE price at Dambulla, H=2 weeks ahead (origin = end of week t,
target = mean of week t+2). Two chronological folds, 6-month embargo, fixed hyperparameters.
Run from repo root:  python -m src.models.baseline_experiment
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.data.load import load_raw, weekly_series
from src.features.build import build_features
from src.evaluation.stats import ape, ae, dm_test, holm

H = 2
CORE = ["Beans", "Brinjal", "Cabbage", "Carrot", "Pumpkin", "Snake gourd", "Tomato",
        "Potato (Local)", "Big Onion (Imp)"]
FOLDS = [("2022-12-31", "2023-07-01", "2024-06-30"),
         ("2023-12-31", "2024-07-01", "2026-02-22")]

def run():
    w, obs = weekly_series(load_raw(), CORE)
    A, FEATS = build_features(w, obs, CORE, H)
    md = ["# Baseline experiment results", "", __doc__.strip(), ""]
    per_veg = []
    for tr_end, te_start, te_end in FOLDS:
        tr = A[A.target_date <= tr_end]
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
        wk = te.groupby(level=0)[["ape_naive", "ape_gb"]].mean()
        md += ["", "Diebold-Mariano, GB vs naive, pooled weekly APE (negative t = GB better):", "",
               "| NW lag | t | p |", "|---|---|---|"]
        for lag in (1, 2, 4):
            t, p = dm_test(wk.ape_gb, wk.ape_naive, lag)
            md.append(f"| {lag}{' (h-1, primary)' if lag == 1 else ''} | {t:.2f} | {p:.3f} |")
        rows = []
        for v, g in te.groupby("veg"):
            t, p = dm_test(g.ape_gb, g.ape_naive, H - 1)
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
    open("reports/baseline_results.md", "w").write("\n".join(md))
    pd.concat(per_veg).round(3).to_csv("reports/baseline_per_vegetable.csv", index=False)
    print("\n".join(md))

if __name__ == "__main__":
    run()
