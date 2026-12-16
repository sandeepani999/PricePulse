"""Weather experiment: does historical weather add predictive value beyond price history?

Plan fixed before any weather-model result was seen (approved 16 Dec 2026):
  M1 naive ("price stays the same")
  M2 gradient boosting, price-history features only
  M3 M2 + 20 rainfall features (4 areas x rain_1w, rain_4w, rain_12w, rain_12w_anom, heavy_4w)
  M4 M3 + 8 temperature features (4 areas x tmax_4w, tmin_4w)
Horizons 2 and 4 weeks; the same two development folds, embargo, hyperparameters and seed as
the baseline experiment. Weather is used only up to 7 days before each forecast origin.
Every model is trained on the same rows and scored on the same rows (asserted below).
Main comparison: M3 vs M2. Success rule: "weather helps" at a horizon only if M3 has lower
MAPE AND lower MAE than M2 in BOTH folds. DM tests are reported, with Holm correction over
the 8 comparisons (M3 vs M2 and M4 vs M2, 2 horizons, 2 folds). Per-vegetable results are exploratory.
Run from repo root:  python -m src.models.weather_experiment
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.data.load import load_raw, weekly_series
from src.features.build import build_features
from src.features.weather import load_weather, weekly_weather_features, feature_names, RAIN_STATS, TEMP_STATS
from src.evaluation.stats import ape, ae, dm_test, holm
from src.models.baseline_experiment import CORE, FOLDS

HORIZONS = (2, 4)
PARAMS = dict(max_iter=300, learning_rate=0.05, random_state=0)


def make_dataset(H, weather):
    w, obs = weekly_series(load_raw(), CORE)
    A, price_feats = build_features(w, obs, CORE, H)
    wx = weekly_weather_features(weather, A.index.unique().sort_values())
    A = A.join(wx, how="left")
    rain = feature_names(weather, RAIN_STATS)
    temp = feature_names(weather, TEMP_STATS)
    feats = {"M2": price_feats, "M3": price_feats + rain, "M4": price_feats + rain + temp}
    return A, feats


def run():
    weather = load_weather()
    rows, vegrows = [], []
    for H in HORIZONS:
        A, feats = make_dataset(H, weather)
        for tr_end, te_start, te_end in FOLDS:
            tr = A[(A.target_date <= tr_end) & A.y_observed]
            te = A[(A.index >= te_start) & (A.index <= te_end) & A.y_observed].copy()
            assert tr.target_date.max() < pd.Timestamp(te_start), "embargo violated"
            # Identical samples for every model: no model-specific row filtering anywhere.
            def key(df):
                return pd.MultiIndex.from_arrays([df.index, df.veg.to_numpy()])
            train_key, test_key = key(tr), key(te)
            te["p_M1"] = te.lag0
            for m, f in feats.items():
                mdl = HistGradientBoostingRegressor(categorical_features=[f.index("item")], **PARAMS)
                mdl.fit(tr[f], tr.y)
                te[f"p_{m}"] = mdl.predict(te[f])
                assert key(tr).equals(train_key) and key(te).equals(test_key), "row sets differ between models"
                assert len(te) == len(test_key)
            assert te[[f"p_{m}" for m in ("M1", "M2", "M3", "M4")]].notna().all().all(), "missing predictions"
            for m in ("M1", "M2", "M3", "M4"):
                te[f"ape_{m}"], te[f"ae_{m}"] = ape(te.y, te[f"p_{m}"]), ae(te.y, te[f"p_{m}"])
            wk = te.groupby(level=0)[[f"{l}_{m}" for l in ("ape", "ae") for m in ("M2", "M3", "M4")]].mean()
            assert len(pd.date_range(wk.index.min(), wk.index.max(), freq="W-SUN")) == len(wk), "gap in weekly series"
            r = dict(horizon=H, fold=te_start, n=len(te), weeks=len(wk))
            for m in ("M1", "M2", "M3", "M4"):
                r[f"MAPE_{m}"], r[f"MAE_{m}"] = te[f"ape_{m}"].mean(), te[f"ae_{m}"].mean()
            for m in ("M3", "M4"):
                for l in ("ape", "ae"):
                    r[f"dm_t_{m}_vs_M2_{l}"], r[f"dm_p_{m}_vs_M2_{l}"] = dm_test(wk[f"{l}_{m}"], wk[f"{l}_M2"], H)
            rows.append(r)
            for v, g in te.groupby("veg"):
                vegrows.append(dict(horizon=H, fold=te_start, vegetable=v, n=len(g),
                                    **{f"MAPE_{m}": g[f"ape_{m}"].mean() for m in ("M1", "M2", "M3", "M4")},
                                    **{f"MAE_{m}": g[f"ae_{m}"].mean() for m in ("M1", "M2", "M3", "M4")}))
    t = pd.DataFrame(rows)
    for l in ("ape", "ae"):   # Holm over the 8 comparisons (M3/M4 vs M2 x 2 horizons x 2 folds), per loss
        p = np.r_[t[f"dm_p_M3_vs_M2_{l}"], t[f"dm_p_M4_vs_M2_{l}"]]
        adj = holm(p); k = len(t)
        t[f"holm_M3_vs_M2_{l}"], t[f"holm_M4_vs_M2_{l}"] = adj[:k], adj[k:]
    v = pd.DataFrame(vegrows)
    t.round(4).to_csv("reports/weather_experiment.csv", index=False)
    v.round(3).to_csv("reports/weather_experiment_per_vegetable.csv", index=False)
    write_report(t, v)


def verdict(t, H, m):
    s = t[t.horizon == H]
    return bool(((s[f"MAPE_{m}"] < s.MAPE_M2) & (s[f"MAE_{m}"] < s.MAE_M2)).all())


def write_report(t, v):
    md = ["# Weather experiment results", "", "```", __doc__.strip(), "```", "",
          "## Errors by model (each row: all four models scored on the same observations)", "",
          "| Weeks ahead | Test period from | n | M1 naive MAPE / MAE | M2 price MAPE / MAE | M3 +rain MAPE / MAE | M4 +rain+temp MAPE / MAE |",
          "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        cells = [f"{getattr(r, f'MAPE_{m}'):.1f}% / Rs {getattr(r, f'MAE_{m}'):.1f}" for m in ("M1", "M2", "M3", "M4")]
        md.append(f"| {r.horizon} | {r.fold} | {r.n} | " + " | ".join(cells) + " |")
    md += ["", "## Diebold-Mariano tests against M2 (negative t = weather model better)", "",
           "| Weeks ahead | Test period from | Comparison | Loss | t | p | Holm p (8 comparisons) |", "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        for m in ("M3", "M4"):
            for l, name in (("ape", "% error"), ("ae", "Rs error")):
                md.append(f"| {r.horizon} | {r.fold} | {m} vs M2 | {name} | {getattr(r, f'dm_t_{m}_vs_M2_{l}'):.2f} | "
                          f"{getattr(r, f'dm_p_{m}_vs_M2_{l}'):.3f} | {getattr(r, f'holm_{m}_vs_M2_{l}'):.3f} |")
    md += ["", "## Pre-registered success rule", "",
           "Weather helps at a horizon only if the model has lower MAPE AND lower MAE than M2 in BOTH test periods.", ""]
    for H in HORIZONS:
        md.append(f"- {H} weeks: M3 (rain) {'PASSES' if verdict(t, H, 'M3') else 'does not pass'}; "
                  f"M4 (rain + temperature) {'PASSES' if verdict(t, H, 'M4') else 'does not pass'}")
    md += ["", "## Per vegetable, MAPE (exploratory, no significance claimed)", "",
           "| Weeks ahead | Test period from | Vegetable | n | M1 | M2 | M3 | M4 |", "|---|---|---|---|---|---|---|---|"]
    for r in v.itertuples():
        md.append(f"| {r.horizon} | {r.fold} | {r.vegetable} | {r.n} | {r.MAPE_M1:.1f}% | {r.MAPE_M2:.1f}% | {r.MAPE_M3:.1f}% | {r.MAPE_M4:.1f}% |")
    open("reports/weather_experiment.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[:md.index("## Per vegetable, MAPE (exploratory, no significance claimed)")]))


if __name__ == "__main__":
    run()
