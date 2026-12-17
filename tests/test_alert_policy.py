"""Checks for the alert-policy experiment: time-safe calibration, threshold rules and the fallback."""
import numpy as np, pandas as pd, pytest
from src.models.baseline_experiment import FOLDS
from src.models import spike_experiment as sx
from src.models import alert_policy as ap


@pytest.fixture(scope="module")
def data():
    return sx.make_dataset()


def test_validation_quarters_are_consecutive_and_inside_training(data):
    A, _ = data
    tr = A[A.target_date <= FOLDS[0][0]]
    inner, val, q = ap.validation_split(tr)
    assert len(q) == 4 and sum(len(x) for x in q) == len(val)
    for a, b in zip(q[:-1], q[1:]):
        assert a.index.max() < b.index.min()
    assert inner.target_date.max() < val.index.min()
    assert val.index.max() < pd.Timestamp(FOLDS[0][1])


def test_calibration_never_uses_later_quarters():
    """Changing the LAST quarter's labels must not change the calibrated probabilities for Q2 or Q3."""
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2020-01-05", periods=52, freq="W-SUN")
    df = pd.DataFrame({"p_raw": rng.uniform(size=52 * 9), "spike": rng.integers(0, 2, 52 * 9)},
                      index=np.repeat(weeks, 9))
    qs = [df[df.index.isin(w)] for w in np.array_split(weeks, 4)]
    a = ap.expanding_calibration(qs)["platt"]["oos"]
    qs2 = [q.copy() for q in qs]; qs2[3]["spike"] = 1 - qs2[3]["spike"]
    b = ap.expanding_calibration(qs2)["platt"]["oos"]
    early = a.index < qs[3].index.min()
    np.testing.assert_allclose(a.p_cal[early], b.p_cal[early])


def test_isotonic_excluded_when_too_few_examples():
    weeks = pd.date_range("2020-01-05", periods=52, freq="W-SUN")
    df = pd.DataFrame({"p_raw": np.linspace(0, 1, 52 * 9), "spike": 0}, index=np.repeat(weeks, 9))
    df.iloc[::20, 1] = 1                                   # very few spikes
    qs = [df[df.index.isin(w)] for w in np.array_split(weeks, 4)]
    assert not ap.expanding_calibration(qs)["isotonic"]["eligible"]


def test_precision_threshold_rules():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0] * 3); p = np.linspace(1, 0, 30)
    assert ap.precision_target_threshold(y, p, target=0.5, min_alerts=5) is not None
    assert ap.precision_target_threshold(y, p, target=0.99, min_alerts=5) is None


def test_weekly_budget_alerts_two_of_nine_per_week_with_name_tiebreak():
    weeks = pd.date_range("2024-01-07", periods=3, freq="W-SUN")
    vegs = list("ABCDEFGHI")
    df = pd.DataFrame({"veg": vegs * 3, "p": 0.5}, index=np.repeat(weeks, 9))
    a = ap.weekly_budget_alerts(df, "p")
    assert a.sum() == 6
    assert list(df.veg[a][:2]) == ["A", "B"]                # ties -> alphabetical


def test_policy_decisions_ignore_test_labels(data):
    A, feats = data
    tr_end, te_start, _ = FOLDS[0]
    p1 = ap.decide_policy(A[A.target_date <= tr_end], feats)
    B = A.copy(); m = B.index >= te_start; B.loc[m, "spike"] = 1 - B.loc[m, "spike"]
    p2 = ap.decide_policy(B[B.target_date <= tr_end], feats)
    assert p1["method"] == p2["method"] and p1["thr_primary"] == p2["thr_primary"] and p1["thr_f1"] == p2["thr_f1"]
