"""Weekly weather features for each forecast origin.

Availability rule (ERA5 is published about 5 days late): a forecast made at origin S
(a Sunday, end of week t) may only use weather up to and including S - 7 days.
Every feature below is computed from daily data on or before that cutoff.

Features per area (pre-registered before looking at any weather-model results):
  rain_1w, rain_4w, rain_12w   total rainfall (mm) in the 7 / 28 / 84 days up to the cutoff
  rain_12w_anom                rain_12w minus its average at the same week of year in
                               EARLIER years only (an expanding climatology, no future data)
  heavy_4w                     number of days with more than 50 mm in the 28 days up to the cutoff
  tmax_4w, tmin_4w             mean daily max / min temperature over the same 28 days
RAIN_FEATURES are used by the "price + rainfall" model, ALL_FEATURES by "price + rainfall + temperature".
"""
import numpy as np, pandas as pd

WEATHER_RAW = "data/raw/weather_era5_daily.csv"
DELAY_DAYS = 7
HEAVY_MM = 50
RAIN_STATS = ["rain_1w", "rain_4w", "rain_12w", "rain_12w_anom", "heavy_4w"]
TEMP_STATS = ["tmax_4w", "tmin_4w"]


def load_weather(path=WEATHER_RAW):
    w = pd.read_csv(path, parse_dates=["date"])
    return w.sort_values(["location", "date"])


def weekly_weather_features(weather, origins, delay_days=DELAY_DAYS):
    """Return one row per origin (Sunday) with columns '<area>_<stat>'."""
    origins = pd.DatetimeIndex(origins)
    # Features are computed on a fixed weekly grid covering all the weather data, then picked
    # out for the requested origins, so a value never depends on which origins were asked for.
    first = weather.date.min() + pd.Timedelta(days=delay_days)
    last = max(weather.date.max() + pd.Timedelta(days=delay_days), origins.max())
    grid = pd.date_range(first, last, freq="W-SUN")
    cutoffs = grid - pd.Timedelta(days=delay_days)
    out = pd.DataFrame(index=grid)
    for area, d in weather.groupby("location"):
        d = d.set_index("date").asfreq("D")          # missing days stay NaN, never filled
        rain, tmax, tmin = d.precipitation_sum, d.temperature_2m_max, d.temperature_2m_min
        daily = pd.DataFrame({
            "rain_1w": rain.rolling(7, min_periods=7).sum(),
            "rain_4w": rain.rolling(28, min_periods=28).sum(),
            "rain_12w": rain.rolling(84, min_periods=84).sum(),
            "heavy_4w": (rain > HEAVY_MM).astype(float).where(rain.notna()).rolling(28, min_periods=28).sum(),
            "tmax_4w": tmax.rolling(28, min_periods=28).mean(),
            "tmin_4w": tmin.rolling(28, min_periods=28).mean(),
        })
        f = daily.reindex(cutoffs)                   # value on the cutoff day = window ending at cutoff
        f.index = grid
        woy = np.minimum(f.index.isocalendar().week.values, 52)
        clim = f.rain_12w.groupby(woy).transform(lambda s: s.shift(1).expanding().mean())
        f["rain_12w_anom"] = f.rain_12w - clim
        for c in RAIN_STATS + TEMP_STATS:
            out[f"{area}_{c}"] = f[c]
    return out.reindex(origins)


def feature_names(weather, stats):
    return [f"{a}_{s}" for a in sorted(weather.location.unique()) for s in stats]
