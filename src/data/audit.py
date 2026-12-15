"""Reproducible data audit: coverage, missing values and long gaps per series."""
import pandas as pd
df = pd.read_csv("data/raw/vegetables_srilanka_2016_2026.csv", parse_dates=["Date"])
out = []
out.append(f"Rows: {len(df)}  Date range: {df.Date.min().date()} to {df.Date.max().date()}")
out.append(f"Items: {sorted(df.Item.unique())}\nMarkets: {sorted(df.Market.unique())}  Types: {sorted(df.Type.unique())}")
out.append(f"Missing prices: {df.Price.isna().sum()}  Zero or negative prices: {(df.Price<=0).sum()}  Min price: {df.Price.min()}")
bd = len(pd.bdate_range(df.Date.min(), df.Date.max()))
rows = []
for (it, mk, ty), d in df.groupby(["Item", "Market", "Type"]):
    v = d.dropna(subset=["Price"]).sort_values("Date")
    gaps = v.Date.diff().dt.days
    rows.append(dict(item=it, market=mk, type=ty, first=v.Date.min().date(), last=v.Date.max().date(),
                     records=len(d), missing=int(d.Price.isna().sum()),
                     valid_share_of_workdays=round(len(v)/bd, 2),
                     max_gap_days=int(gaps.max()), gaps_over_14d=int((gaps > 14).sum())))
t = pd.DataFrame(rows)
t.to_csv("reports/data_audit_per_series.csv", index=False)
out.append("\nPer-series audit:\n" + t.to_string(index=False))
open("reports/data_audit.md", "w").write("```\n" + "\n".join(out) + "\n```\n"); print("\n".join(out[:3])); print("saved reports/")
