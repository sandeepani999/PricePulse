# PricePulse

**Research question:** Can short-term vegetable prices in Sri Lankan wholesale markets be forecast better than a naive "no change" forecast, and does weather information help?

Status: **Phase 1, data audit, price-only baseline and horizon comparison (complete).** Weather experiment (A) and spike classification (B) are next.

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
python -m src.models.baseline_experiment # reports/horizon_comparison.md + baseline_results_h{1,2,4}.md
python -m pytest tests                   # leakage guards
```

## Baseline results (9 core vegetables, Dambulla wholesale, 2 weeks ahead)
| Test period | Naive MAPE / MAE | Gradient boosting MAPE / MAE | DM p, APE loss | DM p, absolute-error loss |
|---|---|---|---|---|
| Jul 2023 to Jun 2024 | 27.3% / Rs 62.1 | 27.1% / Rs 71.0 | 0.93 | 0.14 (GB worse) |
| Jul 2024 to Feb 2026 | 26.5% / Rs 56.5 | 24.7% / Rs 55.2 | 0.061 | 0.60 |

Seasonal naive (same week last year) is far worse: 54.5% and 57.6% MAPE.

**Conclusion:** price history alone does **not** reliably beat the naive forecast. In rupee terms (absolute error) there is no improvement in either period. After Holm correction no vegetable shows a significant difference in either direction. Rises above 10% in two weeks occur in 24% to 51% of weeks depending on vegetable and period. See `reports/review_log.md` for how these numbers changed during review.

## Horizon comparison (1, 2 and 4 weeks ahead)
| Weeks ahead | Test period | Naive MAPE | GB MAPE | DM p (APE) | DM p (abs. error) |
|---|---|---|---|---|---|
| 1 | Jul 2023 to Jun 2024 | 17.8% | 18.2% | 0.59 | 0.012 (GB worse) |
| 1 | Jul 2024 to Feb 2026 | 18.1% | 18.1% | 0.97 | 0.53 |
| 2 | Jul 2023 to Jun 2024 | 27.3% | 27.1% | 0.93 | 0.14 |
| 2 | Jul 2024 to Feb 2026 | 26.5% | 24.7% | 0.061 | 0.60 |
| 4 | Jul 2023 to Jun 2024 | 44.0% | 36.9% | 0.22 | 0.89 |
| 4 | Jul 2024 to Feb 2026 | 38.0% | 30.1% | 0.010 | 0.057 |

The model's advantage grows with the horizon: none at 1 week, small at 2 weeks, 7 to 8 percentage points at 4 weeks (significant in the second period only). A plausible reason is mean reversion: after a spike or a crash, prices tend to drift back, which the naive forecast ignores and the model learns from recent returns and volatility. This is an exploratory result on development folds; the horizon used by the final product (2 or 4 weeks) will be fixed before the one-time holdout test.

## Evaluation design
- Origin = end of week t; target = mean price of week t+2. Every feature uses data up to the origin only; `tests/test_no_leakage.py` truncates the *raw* data at three dates, rebuilds the pipeline and checks features are unchanged.
- Two chronological folds (expanding window), 6-month embargo, fixed hyperparameters; training and scoring use only weeks with an observed (not forward-filled) target.
- Diebold-Mariano test as originally specified: rectangular weights up to lag h-1 = 1 (forecasts issued weekly, 2-week horizon, so consecutive errors share one week's shock), Harvey-Leybourne-Newbold small-sample correction, t(n-1). Newey-West Bartlett lags 2 and 4 reported for robustness. Reported for both APE and absolute-error loss.
- Data integrity: `data/raw/SHA256SUMS` (check with `sha256sum -c data/raw/SHA256SUMS` from inside `data/raw`). `requirements.txt` gives minimum versions; `requirements-lock.txt` records the exact versions the reported results were reproduced with.

## Final holdout (pre-registration)
Both test folds have now been inspected several times, so they are **development** folds. All later experiments (weather, spike classification) will be compared on them, and the chosen final model will be evaluated **once** on data never used so far: Mar to Dec 2026 prices from the Central Bank of Sri Lanka daily reports.

## Next experiments
- **A. Weather:** prices vs prices + rainfall observed *before* the origin vs + other weather. Archived forecasts and realised future weather are separate experiments and never mixed.
- **B. Spike classification:** label = price rises > 10% within 2 weeks; precision, recall, F1, PR-AUC, confusion matrix vs a baseline classifier; class balance reported per vegetable and period.

## Known limitations
- Data ends 2026-03-10; later months need the Central Bank of Sri Lanka daily price reports.
- One pooled model for all vegetables; vegetable-group models are a planned comparison.
