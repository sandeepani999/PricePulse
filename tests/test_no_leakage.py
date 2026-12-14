"""Guards against the leakage mistakes found during the audit."""
import numpy as np, pandas as pd
from src.data.load import load_raw, weekly_series
from src.features.build import build_features

ITEMS = ["Carrot", "Beans"]

def _data():
    w, obs = weekly_series(load_raw(), ITEMS)
    return w, obs, *build_features(w, obs, ITEMS, horizon=2)

def test_zero_prices_are_missing():
    assert (load_raw().Price <= 0).sum() == 0

def test_features_unchanged_when_future_is_deleted():
    """Features at origin t must be identical if all data after t is removed."""
    w, obs, A, feats = _data()
    cut = pd.Timestamp("2022-06-26")
    A_cut, _ = build_features(w[w.index <= cut], obs[obs.index <= cut], ITEMS, horizon=2)
    a = A.loc[A.index == cut - pd.Timedelta(weeks=4), feats].reset_index(drop=True)
    b = A_cut.loc[A_cut.index == cut - pd.Timedelta(weeks=4), feats].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)

def test_target_is_two_weeks_ahead():
    w, obs, A, _ = _data()
    row = A[A.veg == "Carrot"].iloc[100]
    assert np.isclose(row.y, np.log(w["Carrot"].loc[row.name + pd.Timedelta(weeks=2)]))

def test_no_interpolation_only_ffill():
    w, obs = weekly_series(load_raw(), ITEMS)
    filled = w["Carrot"][~obs["Carrot"]].dropna()
    prev = w["Carrot"].shift(1)[~obs["Carrot"]].dropna()
    assert (filled.reindex(prev.index).dropna() == prev.reindex(filled.index).dropna()).all()
