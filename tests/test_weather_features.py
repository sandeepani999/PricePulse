"""Weather features must use only data available at the forecast origin (7-day delay)."""
import numpy as np, pandas as pd, pytest
from src.features.weather import load_weather, weekly_weather_features, DELAY_DAYS

ORIGINS = pd.date_range("2018-01-07", "2025-12-28", freq="W-SUN")


@pytest.fixture(scope="module")
def wx():
    w = load_weather()
    return w, weekly_weather_features(w, ORIGINS)


@pytest.mark.parametrize("origin", ["2019-11-03", "2022-06-26", "2025-11-30"])
def test_features_ignore_weather_after_cutoff(wx, origin):
    """Deleting all weather after (origin - 7 days) must not change features at that origin."""
    w, full = wx
    origin = pd.Timestamp(origin)
    cut = w[w.date <= origin - pd.Timedelta(days=DELAY_DAYS)]
    part = weekly_weather_features(cut, pd.DatetimeIndex([origin]))
    np.testing.assert_allclose(full.loc[origin].to_numpy(float), part.loc[origin].to_numpy(float), equal_nan=True)


def test_rain_inside_delay_window_is_invisible(wx):
    """A huge storm 1 to 6 days before the origin must not appear in that origin's features."""
    w, full = wx
    origin = pd.Timestamp("2022-06-26")
    w2 = w.copy()
    storm = (w2.date > origin - pd.Timedelta(days=DELAY_DAYS)) & (w2.date <= origin)
    w2.loc[storm, "precipitation_sum"] = 999.0
    part = weekly_weather_features(w2, pd.DatetimeIndex([origin]))
    np.testing.assert_allclose(full.loc[origin].to_numpy(float), part.loc[origin].to_numpy(float), equal_nan=True)


def test_rain_1w_matches_manual_sum(wx):
    w, full = wx
    origin = pd.Timestamp("2023-10-15"); cutoff = origin - pd.Timedelta(days=DELAY_DAYS)
    d = w[(w.location == "NuwaraEliya") & (w.date > cutoff - pd.Timedelta(days=7)) & (w.date <= cutoff)]
    assert len(d) == 7
    assert np.isclose(full.loc[origin, "NuwaraEliya_rain_1w"], d.precipitation_sum.sum())


def test_climatology_uses_only_earlier_years(wx):
    """The anomaly in the first year must be missing (no earlier year to compare with)."""
    w = load_weather()
    first = weekly_weather_features(w, pd.date_range("2016-04-03", "2016-12-25", freq="W-SUN"))
    assert first.filter(like="rain_12w_anom").isna().all().all()
