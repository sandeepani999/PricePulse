# PricePulse

**Research question:** Can short-term vegetable prices in Sri Lankan wholesale markets be forecast better than a naive "no change" forecast, and does weather information help?

Status: **Phase 1, data audit and price-only baseline (complete).** Weather experiment (A) and spike classification (B) are next.

## Data
`data/raw/vegetables_srilanka_2016_2026.csv` (kept unchanged): daily retail and wholesale prices for 15 vegetables at Dambulla and Pettah, 2016-08-01 to 2026-03-10, 125,576 rows.
Source: R package **vegetablesSriLanka** v1.1.0 (T. S. Talagala, T. Jayarathne, P. D. Talagala; CRAN; GPL-3), extracted with `src/data/extract_rda.py`.

Preprocessing (all in `src/data/load.py`; nothing written back to raw):
- 25 zero prices (onion series only, 2017-2018) set to missing
- weekly mean, weeks ending Sunday
- gaps forward-filled up to 3 weeks; never interpolated (interpolation uses future values)

## Reproduce
```bash
pip install -r requirements.txt
python -m src.data.audit                 # reports/data_audit.md (+ per-series CSV)
python -m src.models.baseline_experiment # reports/baseline_results.md (+ per-vegetable CSV)
python -m pytest tests                   # leakage guards
```

## Baseline results (9 core vegetables, Dambulla wholesale, 2 weeks ahead)
| Test period | Naive MAPE | Seasonal naive | Gradient boosting | DM p (lag 1 / 2 / 4) |
|---|---|---|---|---|
| Jul 2023 to Jun 2024 | 27.3% | 54.5% | 26.8% (MAE worse: Rs 71.6 vs 62.1) | 0.79 / 0.82 / 0.84 |
| Jul 2024 to Feb 2026 | 26.5% | 57.6% | 24.6% | 0.050 / 0.063 / 0.065 |

**Conclusion:** price history alone does **not** reliably beat the naive forecast. After Holm correction no vegetable shows a significant improvement; the only significant per-vegetable result is imported big onion getting *worse* in the first period (Holm p = 0.048). Rises above 10% in two weeks occur in 24% to 51% of weeks depending on vegetable and period.

## Evaluation design
- Origin = end of week t; target = mean price of week t+2. Every feature uses data up to the origin only (enforced by `tests/test_no_leakage.py`).
- Two chronological folds, 6-month embargo between last training target and first test origin, fixed hyperparameters.
- Only weeks with an observed (not forward-filled) target are scored.
- Diebold-Mariano with Newey-West variance. Forecasts are issued weekly with a 2-week horizon, so consecutive forecast errors share the shock of one week (MA(1) under optimal forecasting); lag h-1 = 1 is primary, lags 2 and 4 reported for robustness.

## Next experiments
- **A. Weather:** prices vs prices + rainfall observed *before* the origin vs + other weather. Archived forecasts and realised future weather are separate experiments and never mixed.
- **B. Spike classification:** label = price rises > 10% within 2 weeks; precision, recall, F1, PR-AUC, confusion matrix vs a baseline classifier; class balance reported per vegetable and period.

## Known limitations
- Data ends 2026-03-10; later months need the Central Bank of Sri Lanka daily price reports.
- One pooled model for all vegetables; vegetable-group models are a planned comparison.
