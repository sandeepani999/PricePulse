"""Feature construction. Every feature uses only information available at the forecast origin."""
import numpy as np, pandas as pd

def build_features(weekly, observed, items, horizon=2):
    frames = []
    for code, it in enumerate(items):
        s = np.log(weekly[it])
        X = pd.DataFrame(index=s.index)
        for k in range(9):
            X[f"lag{k}"] = s.shift(k)
        X["ret1"] = X.lag0 - X.lag1
        X["ret4"] = X.lag0 - X.lag4
        X["roll_std8"] = s.diff().rolling(8).std()
        X["lag_yr"] = s.shift(52 - horizon)
        wk = (X.index + pd.Timedelta(weeks=horizon)).isocalendar().week.values
        X["woy_sin"], X["woy_cos"] = np.sin(2*np.pi*wk/52.1775), np.cos(2*np.pi*wk/52.1775)  # 365.25/7, handles ISO week 53
        X["item"] = code
        X["y"] = s.shift(-horizon)
        X["y_observed"] = observed[it].shift(-horizon).fillna(False).astype(bool)
        X["target_date"] = X.index + pd.Timedelta(weeks=horizon)
        X["veg"] = it
        frames.append(X)
    A = pd.concat(frames).dropna(subset=["y", "lag0", "lag8"])
    feats = [c for c in A.columns if c not in ("y", "y_observed", "target_date", "veg")]
    return A, feats
