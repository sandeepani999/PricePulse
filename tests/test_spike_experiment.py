"""Checks for Experiment B: label, baseline, threshold selection and bootstrap."""
import numpy as np, pandas as pd, pytest
from src.data.load import load_raw, weekly_series
from src.models.baseline_experiment import CORE, FOLDS
from src.models import spike_experiment as sx


@pytest.fixture(scope="module")
def data():
    A, feats = sx.make_dataset()
    w, obs = weekly_series(load_raw(), CORE)
    return A, feats, w, obs


def test_label_uses_recorded_prices_only(data):
    A, _, _, obs = data
    for d, v in zip(A.index, A.veg):
        assert obs.at[d, v] and obs.at[d + pd.Timedelta(weeks=sx.H), v]


def test_label_matches_manual_calculation(data):
    A, _, w, _ = data
    for _, r in A.sample(50, random_state=1).iterrows():
        rise = w.at[r.target_date, r.veg] / w.at[r.name, r.veg] - 1
        assert r.spike == int(rise > sx.RISE)


def test_c0_predicts_training_rate(data):
    A, feats, _, _ = data
    tr_end, te_start, te_end = FOLDS[0]
    tr = A[A.target_date <= tr_end]; te = A[(A.index >= te_start) & (A.index <= te_end)]
    p = sx.fit_predict("C0", feats, tr, te)
    assert np.allclose(p, tr.spike.mean()) and not np.isclose(tr.spike.mean(), te.spike.mean())


def test_threshold_ignores_test_data(data):
    """The alert threshold depends only on training rows: flipping every test label changes nothing."""
    A, feats, _, _ = data
    tr_end, te_start, _ = FOLDS[0]
    tr = A[A.target_date <= tr_end]
    assert tr.index.max() < pd.Timestamp(te_start)
    t1 = sx.choose_threshold("C1", feats, tr)
    B = A.copy(); test_rows = B.index >= te_start
    B.loc[test_rows, "spike"] = 1 - B.loc[test_rows, "spike"]
    t2 = sx.choose_threshold("C1", feats, B[B.target_date <= tr_end])
    assert t1 == t2


def test_rain_features_respect_7_day_delay(data):
    A, feats, _, _ = data
    from src.features.weather import load_weather, weekly_weather_features
    w = load_weather(); origin = pd.Timestamp("2025-12-07")
    late = w.copy(); late.loc[(late.date > origin - pd.Timedelta(days=7)) & (late.date <= origin), "precipitation_sum"] = 999
    a = weekly_weather_features(w, pd.DatetimeIndex([origin])); b = weekly_weather_features(late, pd.DatetimeIndex([origin]))
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_block_bootstrap_keeps_order_inside_blocks():
    weeks = np.arange(100); rng = np.random.default_rng(0)
    s = sx.block_bootstrap_weeks(weeks, rng, block=4)
    assert len(s) == 100
    for i in range(0, 100, 4):
        blk = s[i:i + 4]
        assert np.all(np.diff(blk) == 1)
