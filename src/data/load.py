"""Load raw prices and build weekly series. Raw file is never modified."""
import numpy as np, pandas as pd
RAW = "data/raw/vegetables_srilanka_2016_2026.csv"

def load_raw(path=RAW):
    df = pd.read_csv(path, parse_dates=["Date"])
    df.loc[df.Price <= 0, "Price"] = np.nan            # 25 zero prices -> missing
    return df

def weekly_series(df, items, market="Dambulla", ptype="Wholesale", ffill_limit=3):
    """Weekly (week ending Sunday) mean price per item.
    Returns (filled, observed_mask). Gaps are forward-filled only (never interpolated)."""
    d = df[df.Item.isin(items) & (df.Market == market) & (df.Type == ptype)].dropna()
    w = d.set_index("Date").groupby("Item").Price.resample("W-SUN").mean().unstack(0)
    return w.ffill(limit=ffill_limit), w.notna()
