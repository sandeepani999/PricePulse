"""Experiment B: can we warn that a vegetable's price will rise more than 10% within 2 weeks?

Plan fixed and approved before any result was seen (17 Dec 2026):
  Label   spike = 1 if the mean wholesale price at Dambulla in week t+2 is more than 10% above
          the mean price in week t. Both weeks must have RECORDED prices (no forward-filled values).
  Models  C0 no-skill: predicts the TRAINING spike rate for every test row
          C1 logistic regression on 3 price signals (1-week change, 4-week change,
             log price minus its 8-week mean); the 0.7% of rows with a gap in that history are
             filled with the training-set median inside the pipeline, so all models keep the same rows
          C2 gradient boosting on the price-history features (as M2 in the weather experiment)
          C3 C2 + 20 rainfall features (weather only up to 7 days before the forecast origin)
  All models are trained and scored on identical rows (checked in code).
  Metrics PR-AUC (primary), ROC-AUC, Brier score; precision, recall, F1 and confusion matrix at an
          alert threshold chosen ONLY from training data: fit on training rows whose targets end
          before the last training year, pick the F1-maximising threshold on that last year,
          refit on all training rows, apply the fixed threshold to the test period.
  Uncertainty  moving-block bootstrap over test weeks (4-week blocks, order kept inside each block,
          2,000 resamples, seed 0). Every model is scored on the SAME resampled weeks, and the
          PR-AUC difference is computed per resample. The intervals describe uncertainty about
          this test-period comparison, not a guarantee of future performance.
  Success rules  C2 useful: PR-AUC above C0 and C1 in BOTH test periods, and the 95% interval of
          (C2 - C0) above zero in both. Rain helps: C3 above C2 in both periods, with the 95%
          interval of (C3 - C2) above zero in both. Per-vegetable results are exploratory.
Run from repo root:  python -m src.models.spike_experiment
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve
from src.data.load import load_raw, weekly_series
from src.features.build import build_features
from src.features.weather import load_weather, weekly_weather_features, feature_names, RAIN_STATS
from src.models.baseline_experiment import CORE, FOLDS

H = 2
RISE = 0.10
VAL_WEEKS = 52
N_BOOT, BLOCK, SEED = 2000, 4, 0
MODELS = ("C0", "C1", "C2", "C3")
C1_FEATS = ["ret1", "ret4", "dev8"]


def make_dataset(weather=None, raw=None, with_weather=True):
    """raw: price table to use (default: the original dataset). with_weather=False skips rain features."""
    w, obs = weekly_series(load_raw() if raw is None else raw, CORE)
    A, price_feats = build_features(w, obs, CORE, H)
    A["origin_observed"] = [bool(obs.at[d, v]) for d, v in zip(A.index, A.veg)]
    A["dev8"] = A.lag0 - A[[f"lag{k}" for k in range(8)]].mean(axis=1)
    A["spike"] = (np.exp(A.y - A.lag0) - 1 > RISE).astype(int)
    A = A[A.y_observed & A.origin_observed].copy()      # label from recorded prices only
    if not with_weather:
        return A, {"C1": C1_FEATS, "C2": price_feats}
    weather = load_weather() if weather is None else weather
    A = A.join(weekly_weather_features(weather, A.index.unique().sort_values()), how="left")
    rain = feature_names(weather, RAIN_STATS)
    return A, {"C1": C1_FEATS, "C2": price_feats, "C3": price_feats + rain}


def new_model(name, feats):
    if name == "C1":
        # 0.7% of rows have a gap in the 8-week history; the median is learned from training rows only.
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0,
                                          categorical_features=[feats.index("item")])


def fit_predict(name, feats, tr, te):
    """Probability of a spike for each row of te, using only tr. C0 = training spike rate."""
    if name == "C0":
        return np.full(len(te), tr.spike.mean())
    m = new_model(name, feats[name]).fit(tr[feats[name]], tr.spike)
    return m.predict_proba(te[feats[name]])[:, 1]


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.nanargmax(f1)])


def choose_threshold(name, feats, tr):
    """Threshold from training data only: inner fit before the last training year, F1-max on that year."""
    val_start = tr.index.max() - pd.Timedelta(weeks=VAL_WEEKS)
    inner_tr = tr[tr.target_date < val_start]
    inner_val = tr[tr.index >= val_start]
    assert inner_tr.target_date.max() < inner_val.index.min()
    return best_f1_threshold(inner_val.spike.to_numpy(), fit_predict(name, feats, inner_tr, inner_val))


def block_bootstrap_weeks(weeks, rng, block=BLOCK):
    """Moving-block resample of a sorted array of weeks; order is kept inside each block."""
    n = len(weeks); starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return weeks[idx]


def bootstrap_pr_auc(te, rng):
    weeks = np.sort(te.index.unique().to_numpy())
    by_week = {wk: g for wk, g in te.groupby(level=0)}
    out = []
    for _ in range(N_BOOT):
        s = pd.concat([by_week[wk] for wk in block_bootstrap_weeks(weeks, rng)])
        if s.spike.nunique() < 2:
            continue
        out.append({m: average_precision_score(s.spike, s[f"p_{m}"]) for m in MODELS})
    return pd.DataFrame(out)


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def run():
    A, feats = make_dataset()
    rng = np.random.default_rng(SEED)
    rows, vegrows, alerts = [], [], []
    for tr_end, te_start, te_end in FOLDS:
        tr = A[A.target_date <= tr_end]
        te = A[(A.index >= te_start) & (A.index <= te_end)].copy()
        assert tr.target_date.max() < pd.Timestamp(te_start), "embargo violated"
        test_key = pd.MultiIndex.from_arrays([te.index, te.veg.to_numpy()])
        for m in MODELS:
            te[f"p_{m}"] = fit_predict(m, feats, tr, te)
            thr = choose_threshold(m, feats, tr) if m != "C0" else tr.spike.mean()
            assert pd.MultiIndex.from_arrays([te.index, te.veg.to_numpy()]).equals(test_key)
            alert = te[f"p_{m}"] >= thr
            tp = int((alert & (te.spike == 1)).sum()); fp = int((alert & (te.spike == 0)).sum())
            fn = int((~alert & (te.spike == 1)).sum()); tn = int((~alert & (te.spike == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / (tp + fn)
            alerts.append(dict(fold=te_start, model=m, threshold=thr, TP=tp, FP=fp, FN=fn, TN=tn,
                               precision=prec, recall=rec,
                               F1=2 * prec * rec / (prec + rec) if prec + rec else 0.0))
        boot = bootstrap_pr_auc(te, rng)
        r = dict(fold=te_start, n=len(te), weeks=te.index.nunique(),
                 train_spike_rate=tr.spike.mean(), test_spike_rate=te.spike.mean(), boot_samples=len(boot))
        for m in MODELS:
            r[f"PRAUC_{m}"] = average_precision_score(te.spike, te[f"p_{m}"])
            r[f"ROCAUC_{m}"] = roc_auc_score(te.spike, te[f"p_{m}"]) if m != "C0" else 0.5
            r[f"Brier_{m}"] = brier_score_loss(te.spike, te[f"p_{m}"])
        for a, b in (("C2", "C0"), ("C2", "C1"), ("C3", "C2")):
            d = boot[a] - boot[b]
            r[f"diff_{a}_{b}"] = r[f"PRAUC_{a}"] - r[f"PRAUC_{b}"]
            r[f"ci_lo_{a}_{b}"], r[f"ci_hi_{a}_{b}"] = ci(d)
        rows.append(r)
        for v, g in te.groupby("veg"):
            vr = dict(fold=te_start, vegetable=v, n=len(g), spike_rate=g.spike.mean())
            for m in MODELS[1:]:
                vr[f"PRAUC_{m}"] = average_precision_score(g.spike, g[f"p_{m}"]) if g.spike.nunique() == 2 else np.nan
            vegrows.append(vr)
    t, v, al = pd.DataFrame(rows), pd.DataFrame(vegrows), pd.DataFrame(alerts)
    t.round(4).to_csv("reports/spike_experiment.csv", index=False)
    v.round(3).to_csv("reports/spike_experiment_per_vegetable.csv", index=False)
    al.round(4).to_csv("reports/spike_experiment_alerts.csv", index=False)
    write_report(t, v, al)


def write_report(t, v, al):
    md = ["# Experiment B: spike warning results", "", "```", __doc__.strip(), "```", "",
          "## Ranking quality (all models scored on the same rows)", "",
          "| Test period from | n | Train spike rate | Test spike rate | PR-AUC C0 / C1 / C2 / C3 | ROC-AUC C1 / C2 / C3 | Brier C0 / C1 / C2 / C3 |",
          "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        g = lambda k: " / ".join(f"{getattr(r, f'{k}_{m}'):.3f}" for m in (MODELS if k != "ROCAUC" else MODELS[1:]))
        md.append(f"| {r.fold} | {r.n} | {r.train_spike_rate:.1%} | {r.test_spike_rate:.1%} | {g('PRAUC')} | {g('ROCAUC')} | {g('Brier')} |")
    md += ["", f"## PR-AUC differences with 95% block-bootstrap intervals ({N_BOOT} resamples, {BLOCK}-week blocks)", "",
           "| Test period from | Comparison | Difference | 95% interval |", "|---|---|---|---|"]
    for r in t.itertuples():
        for a, b in (("C2", "C0"), ("C2", "C1"), ("C3", "C2")):
            md.append(f"| {r.fold} | {a} - {b} | {getattr(r, f'diff_{a}_{b}'):+.3f} | "
                      f"[{getattr(r, f'ci_lo_{a}_{b}'):+.3f}, {getattr(r, f'ci_hi_{a}_{b}'):+.3f}] |")
    md += ["", "Intervals describe uncertainty about these test-period comparisons only; with two periods and several comparisons they are read cautiously.",
           "", "## Alerts at the threshold chosen on training data only", "",
           "| Test period from | Model | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in al.itertuples():
        md.append(f"| {r.fold} | {r.model} | {r.threshold:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.F1:.3f} | {r.TP} | {r.FP} | {r.FN} | {r.TN} |")
    c2_ok = all((r.PRAUC_C2 > r.PRAUC_C0) and (r.PRAUC_C2 > r.PRAUC_C1) and (r.ci_lo_C2_C0 > 0) for r in t.itertuples())
    c3_ok = all((r.PRAUC_C3 > r.PRAUC_C2) and (r.ci_lo_C3_C2 > 0) for r in t.itertuples())
    md += ["", "## Pre-registered success rules", "",
           f"- C2 spike warning useful (beats C0 and C1 in both periods, interval vs C0 above zero in both): **{'PASSES' if c2_ok else 'does not pass'}**",
           f"- Rain helps (C3 beats C2 in both periods, interval above zero in both): **{'PASSES' if c3_ok else 'does not pass'}**",
           "", "## Per vegetable (exploratory)", "",
           "| Test period from | Vegetable | n | Spike rate | PR-AUC C1 | PR-AUC C2 | PR-AUC C3 |", "|---|---|---|---|---|---|---|"]
    for r in v.itertuples():
        md.append(f"| {r.fold} | {r.vegetable} | {r.n} | {r.spike_rate:.1%} | {r.PRAUC_C1:.3f} | {r.PRAUC_C2:.3f} | {r.PRAUC_C3:.3f} |")
    open("reports/spike_experiment.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[:md.index("## Per vegetable (exploratory)")]))


if __name__ == "__main__":
    run()
