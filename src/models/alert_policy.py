"""Alert-policy experiment: can C2's spike-risk ranking become useful yes/no alerts?

Plan approved before any result was seen (17 Dec 2026). Horizon 2 weeks, spike = rise > 10%,
model C2 (price history only, no rainfall).

Per fold, the validation year = the last 52 weeks of training origins. Everything is chosen there:
  * Model: C2 trained on rows whose targets end before the validation year. Not refitted afterwards,
    so the calibration matches the model it was fitted for. Its PR-AUC is reported next to the
    original C2 (refitted on all training rows) to show the cost of using one less year.
  * Calibration: none / Platt / isotonic, chosen by expanding-window validation over the 4 quarters
    of the validation year (fit Q1 -> score Q2; fit Q1-2 -> Q3; fit Q1-3 -> Q4), lowest mean Brier.
    Isotonic is eligible only if every fit set has at least 50 spikes and 50 non-spikes.
    The chosen method is then fitted on the whole validation year.
  * Primary alert rule: on the out-of-sample calibrated probabilities from that expanding-window
    validation (Q2-Q4), the threshold with the highest recall whose precision is at least 0.50 and
    that gives at least 10 alerts. If none exists, fallback: each forecast week, alert on the top 20%
    of the vegetables by risk (k = round(0.2 x vegetables that week), at least 1; ties broken by
    vegetable name).
  * Secondary rules (comparison only, also fixed on validation): F1-maximising threshold, weekly
    top-20% budget, alert always; plus the original C2 from Experiment B.
The two development test periods are used once, to score the fixed policy.
Success rules: calibration helps if the calibrated Brier score is below the uncalibrated score of
the same model in BOTH periods. The alert policy is useful if in BOTH periods: the 95% block-bootstrap
interval of lift (precision minus test spike rate) is above zero, recall >= 0.25, and mean alerts
per vegetable per month <= 2. Calibration and usefulness are judged separately.
Run from repo root:  python -m src.models.alert_policy
"""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from src.models.baseline_experiment import FOLDS
from src.models import spike_experiment as sx

PRECISION_TARGET, MIN_VAL_ALERTS = 0.50, 10
BUDGET_SHARE = 0.20
ISO_MIN_EACH_CLASS = 50
WEEKS_PER_MONTH = 52 / 12


# ---------- calibration ----------
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

class Calibrator:
    def __init__(self, method): self.method = method
    def fit(self, p, y):
        if self.method == "platt":
            self.m = LogisticRegression().fit(_logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self
    def predict(self, p):
        if self.method == "none": return np.asarray(p, float)
        if self.method == "platt": return self.m.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return self.m.predict(p)


def validation_split(tr):
    """Inner-train rows (targets end before the validation year) and the 4 consecutive validation quarters."""
    val_start = tr.index.max() - pd.Timedelta(weeks=sx.VAL_WEEKS)
    inner = tr[tr.target_date < val_start]
    val = tr[tr.index >= val_start]
    weeks = np.sort(val.index.unique().to_numpy())
    quarters = [val[val.index.isin(q)] for q in np.array_split(weeks, 4)]
    return inner, val, quarters


def expanding_calibration(quarters, p_col="p_raw"):
    """For each method: out-of-sample calibrated probs on Q2-Q4 (fit only on earlier quarters), Brier, class counts."""
    results = {}
    for method in ("none", "platt", "isotonic"):
        oos, counts = [], []
        for k in (1, 2, 3):
            fit = pd.concat(quarters[:k]); ev = quarters[k]
            assert fit.index.max() < ev.index.min(), "calibration fit must precede evaluation"
            counts.append((int(fit.spike.sum()), int((1 - fit.spike).sum())))
            cal = Calibrator(method).fit(fit[p_col].to_numpy(), fit.spike.to_numpy())
            oos.append(ev.assign(p_cal=cal.predict(ev[p_col].to_numpy())))
        oos = pd.concat(oos)
        eligible = method != "isotonic" or all(pos >= ISO_MIN_EACH_CLASS and neg >= ISO_MIN_EACH_CLASS for pos, neg in counts)
        results[method] = dict(oos=oos, brier=brier_score_loss(oos.spike, oos.p_cal), counts=counts, eligible=eligible)
    return results


# ---------- alert rules ----------
def precision_target_threshold(y, p, target=PRECISION_TARGET, min_alerts=MIN_VAL_ALERTS):
    """Highest-recall threshold with precision >= target and >= min_alerts alerts; None if impossible."""
    best = None
    for t in np.unique(p):
        a = p >= t; n = int(a.sum())
        if n < min_alerts: continue
        prec = y[a].mean(); rec = y[a].sum() / max(y.sum(), 1)
        if prec >= target and (best is None or rec > best[1] or (rec == best[1] and t > best[0])):
            best = (float(t), rec)
    return None if best is None else best[0]


def f1_threshold(y, p):
    return sx.best_f1_threshold(y, p)


def weekly_budget_alerts(df, p_col, share=BUDGET_SHARE):
    """Each forecast week: alert on the top round(share x n) vegetables (>= 1), ties broken by vegetable name."""
    alert = pd.Series(False, index=range(len(df)))
    d = df.reset_index().rename(columns={df.index.name or "index": "origin"})
    for _, g in d.groupby("origin"):
        k = max(1, int(round(share * len(g))))
        top = g.sort_values([p_col, "veg"], ascending=[False, True]).head(k).index
        alert.loc[top] = True
    return alert.to_numpy()


# ---------- evaluation ----------
def alert_metrics(te, alert):
    y = te.spike.to_numpy().astype(bool); a = np.asarray(alert, bool)
    tp, fp = int((a & y).sum()), int((a & ~y).sum()); fn, tn = int((~a & y).sum()), int((~a & ~y).sum())
    months = te.index.nunique() / WEEKS_PER_MONTH; nveg = te.veg.nunique()
    prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / (tp + fn) if tp + fn else np.nan
    return dict(alerts=int(a.sum()), TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec,
                F1=2 * prec * rec / (prec + rec) if prec and rec else 0.0,
                lift=prec - y.mean() if tp + fp else np.nan,
                alerts_per_veg_month=a.sum() / nveg / months,
                false_alarms_per_veg_month=fp / nveg / months,
                missed_per_veg_month=fn / nveg / months)


def lift_interval(te, alert, rng):
    t = te.assign(_a=np.asarray(alert, bool))
    weeks = np.sort(t.index.unique().to_numpy()); by_week = {w: g for w, g in t.groupby(level=0)}
    lifts = []
    for _ in range(sx.N_BOOT):
        s = pd.concat([by_week[w] for w in sx.block_bootstrap_weeks(weeks, rng)])
        if s._a.sum() == 0: continue
        lifts.append(s.spike[s._a].mean() - s.spike.mean())
    return np.percentile(lifts, 2.5), np.percentile(lifts, 97.5)


def decide_policy(tr, feats):
    """Everything fixed from training data only. Returns the decisions and the fitted objects."""
    inner, val, quarters = validation_split(tr)
    raw = sx.fit_predict("C2", feats, inner, val)
    val = val.assign(p_raw=raw)
    quarters = [val[val.index.isin(q.index.unique())] for q in quarters]
    cal_res = expanding_calibration(quarters)
    method = min((m for m in cal_res if cal_res[m]["eligible"]), key=lambda m: cal_res[m]["brier"])
    oos = cal_res[method]["oos"]
    y, p = oos.spike.to_numpy(), oos.p_cal.to_numpy()
    thr_primary = precision_target_threshold(y, p)
    calibrator = Calibrator(method).fit(val.p_raw.to_numpy(), val.spike.to_numpy())
    return dict(inner=inner, method=method, calibration=cal_res, thr_primary=thr_primary,
                thr_f1=f1_threshold(y, p), calibrator=calibrator,
                primary_rule="precision >= 0.50 threshold" if thr_primary is not None else "fallback: weekly top 20%")


def run():
    A, feats = sx.make_dataset()
    rng = np.random.default_rng(sx.SEED)
    summary, alerts_rows, calib_rows, rel_rows = [], [], [], []
    for tr_end, te_start, te_end in FOLDS:
        tr = A[A.target_date <= tr_end]
        te = A[(A.index >= te_start) & (A.index <= te_end)].copy()
        assert tr.target_date.max() < pd.Timestamp(te_start), "embargo violated"
        pol = decide_policy(tr, feats)                      # no test data used up to here
        for m, r in pol["calibration"].items():
            calib_rows.append(dict(fold=te_start, method=m, val_brier_q2_q4=r["brier"], eligible=r["eligible"],
                                   fit_counts_pos_neg=str(r["counts"]), chosen=m == pol["method"]))
        te["p_raw"] = sx.fit_predict("C2", feats, pol["inner"], te)
        te["p_cal"] = pol["calibrator"].predict(te.p_raw.to_numpy())
        te["p_orig"] = sx.fit_predict("C2", feats, tr, te)            # original C2 from Experiment B
        thr_orig = sx.choose_threshold("C2", feats, tr)
        s = dict(fold=te_start, n=len(te), weeks=te.index.nunique(), test_spike_rate=te.spike.mean(),
                 calibration_method=pol["method"], primary_rule=pol["primary_rule"],
                 thr_primary=pol["thr_primary"], thr_f1=pol["thr_f1"],
                 PRAUC_original_C2=average_precision_score(te.spike, te.p_orig),
                 PRAUC_policy_model=average_precision_score(te.spike, te.p_raw),
                 Brier_original_C2=brier_score_loss(te.spike, te.p_orig),
                 Brier_uncalibrated=brier_score_loss(te.spike, te.p_raw),
                 Brier_calibrated=brier_score_loss(te.spike, te.p_cal))
        summary.append(s)
        bins = pd.cut(te.p_cal, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
        for b, g in te.groupby(bins, observed=True):
            rel_rows.append(dict(fold=te_start, bin=str(b), n=len(g), mean_predicted=g.p_cal.mean(), actual_spike_rate=g.spike.mean()))
        rules = {
            "PRIMARY: " + pol["primary_rule"]: (te.p_cal >= pol["thr_primary"]).to_numpy() if pol["thr_primary"] is not None
                                              else weekly_budget_alerts(te, "p_cal"),
            "F1 threshold (calibrated)": (te.p_cal >= pol["thr_f1"]).to_numpy(),
            "Weekly top 20%": weekly_budget_alerts(te, "p_cal"),
            "Alert always": np.ones(len(te), bool),
            "Original C2 (Experiment B)": (te.p_orig >= thr_orig).to_numpy(),
        }
        for name, a in rules.items():
            m = alert_metrics(te, a)
            m["lift_ci_lo"], m["lift_ci_hi"] = lift_interval(te, a, rng) if a.any() else (np.nan, np.nan)
            alerts_rows.append(dict(fold=te_start, rule=name, **m))
    S, AL, CB, RL = map(pd.DataFrame, (summary, alerts_rows, calib_rows, rel_rows))
    S.round(4).to_csv("reports/alert_policy_summary.csv", index=False)
    AL.round(4).to_csv("reports/alert_policy_rules.csv", index=False)
    CB.round(4).to_csv("reports/alert_policy_calibration_choice.csv", index=False)
    RL.round(4).to_csv("reports/alert_policy_reliability.csv", index=False)
    write_report(S, AL, CB, RL)


def write_report(S, AL, CB, RL):
    md = ["# Alert-policy experiment results", "", "```", __doc__.strip(), "```", "",
          "## Decisions fixed on validation data (before scoring the test periods)", "",
          "| Test period from | Method | Validation Brier (Q2-Q4) | Isotonic eligible | Fit-set spikes / non-spikes | Chosen |", "|---|---|---|---|---|---|"]
    for r in CB.itertuples():
        md.append(f"| {r.fold} | {r.method} | {r.val_brier_q2_q4:.4f} | {r.eligible} | {r.fit_counts_pos_neg} | {'yes' if r.chosen else ''} |")
    md += ["", "| Test period from | Calibration | Primary rule | Primary threshold | F1 threshold |", "|---|---|---|---|---|"]
    for r in S.itertuples():
        thr = f"{r.thr_primary:.3f}" if pd.notna(r.thr_primary) else "none reached 0.50"
        md.append(f"| {r.fold} | {r.calibration_method} | {r.primary_rule} | {thr} | {r.thr_f1:.3f} |")
    md += ["", "## Ranking and calibration on the test periods", "",
           "| Test period from | Spike rate | PR-AUC original C2 | PR-AUC policy model | Brier original C2 | Brier uncalibrated | Brier calibrated |", "|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        md.append(f"| {r.fold} | {r.test_spike_rate:.1%} | {r.PRAUC_original_C2:.3f} | {r.PRAUC_policy_model:.3f} | {r.Brier_original_C2:.4f} | {r.Brier_uncalibrated:.4f} | {r.Brier_calibrated:.4f} |")
    md += ["", "Reliability (calibrated probabilities):", "", "| Test period from | Probability bin | n | Mean predicted | Actual spike rate |", "|---|---|---|---|---|"]
    for r in RL.itertuples():
        md.append(f"| {r.fold} | {r.bin} | {r.n} | {r.mean_predicted:.3f} | {r.actual_spike_rate:.3f} |")
    md += ["", "## Alert rules on the test periods", "",
           "| Test period from | Rule | Precision | Recall | Lift (95% interval) | Alerts / veg / month | False alarms / veg / month | Missed spikes / veg / month | TP | FP | FN | TN |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in AL.itertuples():
        md.append(f"| {r.fold} | {r.rule} | {r.precision:.3f} | {r.recall:.3f} | {r.lift:+.3f} [{r.lift_ci_lo:+.3f}, {r.lift_ci_hi:+.3f}] | "
                  f"{r.alerts_per_veg_month:.2f} | {r.false_alarms_per_veg_month:.2f} | {r.missed_per_veg_month:.2f} | {r.TP} | {r.FP} | {r.FN} | {r.TN} |")
    cal_ok = bool((S.Brier_calibrated < S.Brier_uncalibrated).all())
    prim = AL[AL.rule.str.startswith("PRIMARY")]
    use_ok = bool(((prim.lift_ci_lo > 0) & (prim.recall >= 0.25) & (prim.alerts_per_veg_month <= 2)).all())
    md += ["", "## Pre-registered success rules (judged separately)", "",
           f"- Calibration helps (calibrated Brier below uncalibrated in both periods): **{'PASSES' if cal_ok else 'does not pass'}**",
           f"- Primary alert policy useful (lift interval above zero, recall >= 0.25, <= 2 alerts per vegetable per month, in both periods): **{'PASSES' if use_ok else 'does not pass'}**",
           "", "Lift intervals describe uncertainty about these test periods only."]
    open("reports/alert_policy.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[md.index("## Decisions fixed on validation data (before scoring the test periods)"):]))


if __name__ == "__main__":
    run()
