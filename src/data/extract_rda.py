"""Extract the vegetablesSriLanka R dataset (CRAN package v1.1.0, GPL-3) to CSV.
Source: https://github.com/cran/vegetablesSriLanka  (data/vegetables.srilanka.rda)
Usage: python src/01_extract_data.py <path_to_vegetables.srilanka.rda>
"""
import sys, pyreadr, pandas as pd
df = list(pyreadr.read_r(sys.argv[1]).values())[0]
df["Date"] = pd.to_datetime(df["Date"]).dt.date
df.to_csv("data/raw/vegetables_srilanka_2016_2026.csv", index=False)
print("rows:", len(df), "->", "data/raw/vegetables_srilanka_2016_2026.csv")
