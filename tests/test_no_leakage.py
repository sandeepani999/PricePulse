"""Guards against leakage. The key test truncates the RAW data and rebuilds the whole pipeline."""
import numpy as np, pandas as pd, pytest
from src.data.load import load_raw, weekly_series
from src.features.build import build_features

ITEMS = ["Carrot", "Beans", "Tomato"]
H = 2

@pytest.fixture(scope="module")
def full():
    raw = load_raw(); w, obs = weekly_series(raw, ITEMS)
    A, feats = build_features(w, obs, ITEMS, H)
    return raw, w, A, feats

def test_zero_prices_are_missing(full):
    assert (full[0].Price <= 0).sum() == 0

@pytest.mark.parametrize("cut", ["2019-03-03", "2022-06-26", "2025-01-05"])
def test_features_identical_when_future_raw_data_is_removed(full, cut):
    raw, _, A, feats = full
    cut = pd.Timestamp(cut)
    w2, o2 = weekly_series(raw[raw.Date <= cut], ITEMS)
    A2, _ = build_features(w2, o2, ITEMS, H)
    origin = cut - pd.Timedelta(weeks=H)          # last origin whose target is still inside the truncated data
    a = A.loc[A.index == origin, feats].astype(float).to_numpy()
    b = A2.loc[A2.index == origin, feats].astype(float).to_numpy()
    assert a.shape == b.shape and a.size > 0
    assert np.allclose(a, b, equal_nan=True)

def test_target_is_two_weeks_ahead(full):
    _, w, A, _ = full
    row = A[A.veg == "Carrot"].iloc[100]
    assert np.isclose(row.y, np.log(w["Carrot"].loc[row.name + pd.Timedelta(weeks=H)]))

def test_gaps_are_forward_filled_not_interpolated(full):
    raw, w, _, _ = full
    _, obs = weekly_series(raw, ITEMS)
    filled_weeks = obs.index[~obs["Carrot"] & w["Carrot"].notna()]
    assert len(filled_weeks) > 0
    for d in filled_weeks:
        assert w["Carrot"].loc[d] == w["Carrot"].shift(1).loc[d]
