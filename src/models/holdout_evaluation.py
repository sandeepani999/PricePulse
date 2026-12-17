"""Final holdout evaluation, implementing reports/holdout_preregistration.md (approved 17 Dec 2026).

Frozen models, trained ONCE on rows whose targets end on or before TRAIN_TARGET_END, applied to
forecast origins from HOLDOUT_START onwards. Only the predefined price-history inputs update week by
week. No weather, no calibration, no tuning.
  H1 (primary) weekly top-2 ranking by C2 spike risk: 95% block-bootstrap interval of lift above zero
                AND recall >= 0.25
  H2           PR-AUC(C2) - PR-AUC(C0): 95% interval above zero
  H3           4-week M2 vs naive: lower MAPE AND lower MAE
Fewer than 20 forecast weeks with recorded labels for a hypothesis -> "inconclusive".
Bootstrap: 4-week time blocks (all 9 vegetables of a week kept together), 2,000 resamples, seed 0;
H1 and H2 are computed on the same resamples. Every result is described as preliminary.

Dry run (development data only, for checking the code; results are NOT the holdout test):
    python -m src.models.holdout_evaluation --dry-run
Real run (once, after the parser has passed the gate check):
    python -m src.models.holdout_evaluation --holdout-prices data/raw/<holdout file>.csv
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from src.data.load import load_raw, weekly_series
from src.features.build import build_features
from src.evaluation.stats import ape, ae
from src.models.baseline_experiment import CORE
from src.models import spike_experiment as sx
from src.models import alert_policy as ap

TRAIN_TARGET_END, HOLDOUT_START = "2026-03-08", "2026-03-15"
DRY_TRAIN_TARGET_END, DRY_HOLDOUT_START = "2025-03-09", "2025-03-16"   # mechanics check on old data
ORIGINAL_DATA_END = "2026-03-10"
MIN_WEEKS, MIN_RECALL = 20, 0.25
PARAMS = dict(max_iter=300, learning_rate=0.05, random_state=0)


def load_prices(holdout_file=None):
    """Original dataset, plus holdout rows dated after the original data ends."""
    raw = load_raw()
    if holdout_file:
        h = pd.read_csv(holdout_file, parse_dates=["Date"])
        h = h[h.Date > pd.Timestamp(ORIGINAL_DATA_END)]
        h.loc[h.Price <= 0, "Price"] = np.nan
        raw = pd.concat([raw, h[raw.columns]], ignore_index=True)
    return raw


def split(A, train_target_end, holdout_start):
    tr = A[A.target_date <= train_target_end]
    ho = A[A.index >= holdout_start].copy()
    assert tr.target_date.max() < pd.Timestamp(holdout_start), "a training target falls in the holdout"
    return tr, ho


def spike_part(raw, train_target_end, holdout_start, rng):
    A, feats = sx.make_dataset(raw=raw, with_weather=False)
    tr, ho = split(A, train_target_end, holdout_start)
    for m in ("C0", "C1", "C2"):
        ho[f"p_{m}"] = sx.fit_predict(m, feats, tr, ho)          # trained once, frozen
    ho["top2"] = ap.weekly_budget_alerts(ho, "p_C2")
    weeks = np.sort(ho.index.unique().to_numpy())
    res = dict(weeks=len(weeks), n=len(ho), spikes=int(ho.spike.sum()), spike_rate=ho.spike.mean())
    m = ap.alert_metrics(ho, ho.top2.to_numpy())
    res.update({f"H1_{k}": v for k, v in m.items()})
    res["PRAUC_C0"], res["PRAUC_C1"], res["PRAUC_C2"] = (average_precision_score(ho.spike, ho[f"p_{k}"]) for k in ("C0", "C1", "C2"))
    by_week = {w: g for w, g in ho.groupby(level=0)}
    lifts, diffs = [], []
    for _ in range(sx.N_BOOT):                                   # same resample for H1 and H2
        s = pd.concat([by_week[w] for w in sx.block_bootstrap_weeks(weeks, rng)])
        if s.spike.nunique() < 2 or s.top2.sum() == 0:
            continue
        lifts.append(s.spike[s.top2].mean() - s.spike.mean())
        diffs.append(average_precision_score(s.spike, s.p_C2) - average_precision_score(s.spike, s.p_C0))
    res["boot_samples"] = len(lifts)
    res["H1_lift_lo"], res["H1_lift_hi"] = np.percentile(lifts, [2.5, 97.5])
    res["H2_diff"] = res["PRAUC_C2"] - res["PRAUC_C0"]
    res["H2_lo"], res["H2_hi"] = np.percentile(diffs, [2.5, 97.5])
    enough = len(weeks) >= MIN_WEEKS
    res["H1_verdict"] = "inconclusive" if not enough else ("PASSES" if res["H1_lift_lo"] > 0 and res["H1_recall"] >= MIN_RECALL else "does not pass")
    res["H2_verdict"] = "inconclusive" if not enough else ("PASSES" if res["H2_lo"] > 0 else "does not pass")
    per_veg = ho.groupby("veg").apply(lambda g: pd.Series(dict(
        n=len(g), spike_rate=g.spike.mean(), top2_alerts=int(g.top2.sum()),
        top2_precision=g.spike[g.top2].mean() if g.top2.any() else np.nan,
        PRAUC_C2=average_precision_score(g.spike, g.p_C2) if g.spike.nunique() == 2 else np.nan)), include_groups=False)
    return res, per_veg


def price_part(raw, H, train_target_end, holdout_start):
    w, obs = weekly_series(raw, CORE)
    A, feats = build_features(w, obs, CORE, H)
    tr, ho = split(A, train_target_end, holdout_start)
    tr, ho = tr[tr.y_observed], ho[ho.y_observed].copy()
    m = HistGradientBoostingRegressor(categorical_features=[feats.index("item")], **PARAMS).fit(tr[feats], tr.y)
    ho["p"] = m.predict(ho[feats])
    r = dict(horizon=H, weeks=ho.index.nunique(), n=len(ho),
             MAPE_naive=ape(ho.y, ho.lag0).mean(), MAPE_M2=ape(ho.y, ho.p).mean(),
             MAE_naive=ae(ho.y, ho.lag0).mean(), MAE_M2=ae(ho.y, ho.p).mean())
    if H == 4:
        enough = r["weeks"] >= MIN_WEEKS
        r["H3_verdict"] = "inconclusive" if not enough else (
            "PASSES" if r["MAPE_M2"] < r["MAPE_naive"] and r["MAE_M2"] < r["MAE_naive"] else "does not pass")
    return r


def run(holdout_file=None, dry_run=False):
    train_end, start = (DRY_TRAIN_TARGET_END, DRY_HOLDOUT_START) if dry_run else (TRAIN_TARGET_END, HOLDOUT_START)
    raw = load_prices(None if dry_run else holdout_file)
    rng = np.random.default_rng(sx.SEED)
    spike, per_veg = spike_part(raw, train_end, start, rng)
    price = [price_part(raw, H, train_end, start) for H in (2, 4)]
    gate = json.load(open("reports/holdout_gate.json")) if (not dry_run and os.path.exists("reports/holdout_gate.json")) else None
    write_report(spike, per_veg, price, gate, dry_run, train_end, start)


def write_report(s, per_veg, price, gate, dry_run, train_end, start):
    title = "Holdout evaluation: DRY RUN on development data (mechanics check, not the holdout test)" if dry_run else "Final holdout results (preliminary)"
    md = [f"# {title}", "",
          f"Models trained once on targets up to {train_end}; forecast origins from {start}. "
          f"{s['weeks']} forecast weeks, {s['n']} vegetable-weeks, {s['spikes']} spikes ({s['spike_rate']:.1%}).", ""]
    if gate:
        md += [f"Data-quality gate: coverage {gate['coverage']:.1%}, accuracy {gate['accuracy']:.1%} (both must be at least 95%).", ""]
    md += ["## H1 (primary): weekly top-2 spike-risk ranking", "",
           "| Precision | Recall | Lift (95% interval) | Alerts / veg / month | False alarms / veg / month | Missed spikes / veg / month | Verdict |", "|---|---|---|---|---|---|---|",
           f"| {s['H1_precision']:.3f} | {s['H1_recall']:.3f} | {s['H1_lift']:+.3f} [{s['H1_lift_lo']:+.3f}, {s['H1_lift_hi']:+.3f}] | "
           f"{s['H1_alerts_per_veg_month']:.2f} | {s['H1_false_alarms_per_veg_month']:.2f} | {s['H1_missed_per_veg_month']:.2f} | **{s['H1_verdict']}** |", "",
           "## H2: C2 spike-risk ranking vs no skill", "",
           "| PR-AUC C0 | PR-AUC C1 (reported only) | PR-AUC C2 | C2 - C0 (95% interval) | Verdict |", "|---|---|---|---|---|",
           f"| {s['PRAUC_C0']:.3f} | {s['PRAUC_C1']:.3f} | {s['PRAUC_C2']:.3f} | {s['H2_diff']:+.3f} [{s['H2_lo']:+.3f}, {s['H2_hi']:+.3f}] | **{s['H2_verdict']}** |", "",
           "## H3: 4-week price forecast vs naive (2 weeks reported only)", "",
           "| Weeks ahead | Forecast weeks | n | Naive MAPE / MAE | M2 MAPE / MAE | Verdict |", "|---|---|---|---|---|---|"]
    for r in price:
        md.append(f"| {r['horizon']} | {r['weeks']} | {r['n']} | {r['MAPE_naive']:.1f}% / Rs {r['MAE_naive']:.1f} | "
                  f"{r['MAPE_M2']:.1f}% / Rs {r['MAE_M2']:.1f} | **{r.get('H3_verdict', 'reported only')}** |")
    md += ["", f"Bootstrap: 4-week blocks of whole weeks, {sx.N_BOOT} resamples ({s['boot_samples']} usable), seed {sx.SEED}; H1 and H2 on the same resamples. "
           "All results are preliminary: the holdout is small. Each hypothesis is reported independently.", "",
           "## Per vegetable (exploratory)", "", "| Vegetable | n | Spike rate | Top-2 alerts | Top-2 precision | PR-AUC C2 |", "|---|---|---|---|---|---|"]
    for v, r in per_veg.iterrows():
        md.append(f"| {v} | {int(r.n)} | {r.spike_rate:.1%} | {int(r.top2_alerts)} | {r.top2_precision:.3f} | {r.PRAUC_C2:.3f} |")
    out = "reports/holdout_dryrun.md" if dry_run else "reports/holdout_results.md"
    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md[:md.index("## Per vegetable (exploratory)")]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--holdout-prices")
    a = p.parse_args()
    if not a.dry_run and not a.holdout_prices:
        p.error("give --dry-run, or --holdout-prices <file> for the real (one-time) run")
    run(a.holdout_prices, a.dry_run)
