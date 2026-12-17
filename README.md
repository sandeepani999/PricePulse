# PricePulse

**Research question:** Can short-term vegetable prices in Sri Lankan wholesale markets be forecast better than a naive "no change" forecast, and does weather information help?

Status: **development experiments complete** (data audit, baseline, horizons, weather, spike warning, alert policy). Next: the one-time final holdout test, pre-registered in `reports/holdout_preregistration.md`.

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
python -m src.data.download_weather      # data/raw/weather_era5_daily.csv (+ .meta.json); already committed
python -m src.models.weather_experiment  # reports/weather_experiment.md (+ 2 CSVs)
python -m src.models.spike_experiment    # reports/spike_experiment.md (+ 3 CSVs), about 1 minute
python -m src.models.alert_policy        # reports/alert_policy.md (+ 4 CSVs), about 1-2 minutes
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

## Weather experiment (A): does weather add value beyond price history?
Daily rainfall and temperature (ERA5 reanalysis via Open-Meteo, ~25 km grid) for the main supply areas: Nuwara Eliya, Welimada, Dambulla and Anuradhapura. Weekly features per area: rainfall over 1, 4 and 12 weeks, 12-week rainfall versus the normal for that time of year (earlier years only), heavy-rain days (> 50 mm) in 4 weeks, and 4-week mean max/min temperature. **Only weather up to 7 days before each forecast origin is used**, because ERA5 is published with a delay of about 5 days (enforced by `tests/test_weather_features.py`).

The plan and success rule were fixed before any result was seen. M1 = naive, M2 = price history only, M3 = M2 + 20 rainfall features, M4 = M3 + 8 temperature features. All models were trained and scored on identical rows (checked in code). Weather "helps" only if it lowers **both** MAPE and rupee error versus M2 in **both** test periods.

| Weeks ahead | Test period | M1 naive | M2 price | M3 + rain | M4 + rain + temp |
|---|---|---|---|---|---|
| 2 | Jul 2023 to Jun 2024 | 27.3% / Rs 62.1 | 27.1% / Rs 71.0 | 28.4% / Rs 81.2 | 27.3% / Rs 77.8 |
| 2 | Jul 2024 to Feb 2026 | 26.5% / Rs 56.5 | 24.7% / Rs 55.2 | 23.8% / Rs 56.5 | 23.6% / Rs 54.9 |
| 4 | Jul 2023 to Jun 2024 | 44.0% / Rs 93.1 | 36.9% / Rs 91.7 | 36.9% / Rs 103.0 | 34.9% / Rs 98.6 |
| 4 | Jul 2024 to Feb 2026 | 38.0% / Rs 77.7 | 30.1% / Rs 67.0 | 29.5% / Rs 68.9 | 28.8% / Rs 65.4 |

(MAPE / mean absolute error in rupees.)

**Result: neither M3 nor M4 passes the success rule at 2 or 4 weeks.** Weather tends to lower percentage error slightly in the newer period but raises rupee error in 6 of the 8 comparisons. No comparison with M2 is significant after Holm correction (lowest Holm-adjusted p = 0.35); the one raw p below 0.05 (2 weeks, Jul 2023 to Jun 2024, rupee error, p = 0.044) points to rain making the forecast *worse*. **Conclusion: historical weather from these four areas adds no reliable predictive value beyond price history at 2 or 4 weeks.** Possible reasons, not tested: prices may already absorb recent weather; the grid is coarse for hill country; 20 to 28 extra features on about 3,000 training rows invite overfitting. Further weather variants are not tried on these development folds, to avoid searching until something looks significant. Full tables, including per-vegetable results: `reports/weather_experiment.md`.

## Spike-warning experiment (B): will the price rise more than 10% within 2 weeks?
Label: 1 if the mean wholesale price in week t+2 is more than 10% above week t, using **recorded prices in both weeks** (no forward-filled values); 4,239 rows, 35% spikes overall. Models, all trained and scored on identical rows: C0 no-skill (training spike rate), C1 logistic regression on 3 price signals, C2 gradient boosting on price history, C3 = C2 + rainfall (7-day delay). The plan, alert-threshold rule and success rules were approved before any result was seen.

| Test period | Spike rate | PR-AUC C0 | C1 | **C2** | C3 | C2 - C0 (95% interval) | C3 - C2 (95% interval) |
|---|---|---|---|---|---|---|---|
| Jul 2023 to Jun 2024 | 37.2% | 0.372 | 0.469 | **0.560** | 0.593 | +0.188 [+0.108, +0.256] | +0.033 [-0.049, +0.114] |
| Jul 2024 to Feb 2026 | 33.3% | 0.333 | 0.354 | **0.453** | 0.495 | +0.120 [+0.082, +0.178] | +0.042 [-0.012, +0.085] |

Intervals: moving-block bootstrap over test weeks (4-week blocks, 2,000 resamples, all models on the same resamples). They describe uncertainty about these test periods only.

**Results:**
- **C2 passes its success rule:** it ranks risky weeks above safe ones better than both the no-skill and the logistic baseline in both periods. Price history has little value for predicting the *price*, but real value for ranking *spike risk*.
- **Rain does not pass:** C3 is ahead of C2 in both periods, but both intervals include zero.
- **The alerts are not yet useful.** The alert threshold was chosen, as agreed, by maximising F1 on the last training year. It came out very low, so C2 alerts in most weeks: recall 0.98 and 0.86, precision only 0.39 and 0.38 (spike rates 0.37 and 0.33). With weak signals and a 35% spike rate, F1 is maximised by alerting almost always. Brier scores show C2's probabilities are no better calibrated than the training spike rate. The threshold was not changed after seeing these results; improving the alert policy is a separate, future step.

Full tables, confusion matrices and per-vegetable results: `reports/spike_experiment.md`.

## Alert-policy experiment: can the spike-risk ranking become yes/no alerts?
Plan approved before any result was seen. Model C2 (price history only). In each fold, everything was decided on the last training year: calibration method (none / Platt / isotonic, chosen by expanding-window validation over its 4 quarters; isotonic needed at least 50 spikes and 50 non-spikes in every fit and was excluded in both folds), and the alert threshold (highest recall with precision at least 0.50 and at least 10 validation alerts, else a weekly top-20% fallback). The threshold was then frozen and applied to the test periods.

| Test period | Calibration chosen | Brier uncalibrated / calibrated | Primary rule: precision / recall / alerts per vegetable per month | Weekly top 20% (secondary): precision / recall / lift (95% interval) |
|---|---|---|---|---|
| Jul 2023 to Jun 2024 | Platt | 0.274 / 0.213 | 0.500 / 0.619 / 1.98 | 0.481 / 0.290 / +0.109 [+0.034, +0.200] |
| Jul 2024 to Feb 2026 | none | 0.243 / 0.243 | 0.355 / 0.788 / 3.17 | 0.418 / 0.278 / +0.085 [+0.024, +0.152] |

**Results: neither pre-registered rule passes.**
- *Calibration* helped clearly in the first period (and beat the original C2's Brier of 0.236), but validation chose no calibration for the second period, so the rule could not pass there.
- *Primary alert rule:* in the first period it met every condition (precision 0.50, recall 0.62, lift interval above zero, 1.98 alerts per vegetable per month). In the second period the frozen threshold was far too low: 0.36 precision and 3.2 alerts per vegetable per month.
- **Why:** the reliability table shows the probability scale shifted between the validation year and the second test period (predicted 0.86 became an actual spike rate of 0.47; predicted 0.10 became 0.26). A threshold on a probability is only reliable if that scale is stable.
- Dropping the last training year to keep calibration honest cost ranking quality (PR-AUC 0.550 vs 0.560, and 0.409 vs 0.453).
- **Exploratory, not a pass:** the weekly top-20% rule (the 2 riskiest of 9 vegetables each week) would have met all three usefulness conditions in both periods. It was a secondary rule and this was seen after the results, so it is carried into the final holdout as a pre-registered hypothesis rather than claimed here. It relies only on C2's ranking, which has been consistently better than chance, and not on the probability level, which shifts.

**Conclusion:** reliable yes/no alerts from a probability threshold are not achievable with these signals. The application will show a **weekly spike-risk ranking**, not probabilities or yes/no alerts. Full tables: `reports/alert_policy.md`.

## Evaluation design
- Origin = end of week t; target = mean price of week t+2. Every feature uses data up to the origin only; `tests/test_no_leakage.py` truncates the *raw* data at three dates, rebuilds the pipeline and checks features are unchanged.
- Two chronological folds (expanding window), 6-month embargo, fixed hyperparameters; training and scoring use only weeks with an observed (not forward-filled) target.
- Diebold-Mariano test as originally specified: rectangular weights up to lag h-1 = 1 (forecasts issued weekly, 2-week horizon, so consecutive errors share one week's shock), Harvey-Leybourne-Newbold small-sample correction, t(n-1). Newey-West Bartlett lags 2 and 4 reported for robustness. Reported for both APE and absolute-error loss.
- Data integrity: `data/raw/SHA256SUMS` (check with `sha256sum -c data/raw/SHA256SUMS` from inside `data/raw`). `requirements.txt` gives minimum versions; `requirements-lock.txt` records the exact versions the reported results were reproduced with.

## Final holdout (pre-registration)
Both test folds have been inspected many times, so they are **development** folds. The final models, rules and success criteria are fixed in `reports/holdout_preregistration.md`, committed **before** any post-March-2026 data is collected, and will be evaluated **once** on Central Bank of Sri Lanka daily report prices from 11 Mar 2026 onwards.

## Next experiments
- **Final holdout data:** a parser for the Central Bank daily price reports, checked against the existing dataset on overlapping dates before any holdout row is used.
- **Final holdout test:** one run of the pre-registered evaluation.
- **Application:** API and dashboard built on what the evidence supports (weekly spike-risk ranking, 4-week forecast with its measured error).

## Known limitations
- Weather is ERA5 reanalysis at ~25 km for one point per area, not rain-gauge data; weather *forecasts* (for future weeks) were not tested.
- Data ends 2026-03-10; later months need the Central Bank of Sri Lanka daily price reports.
- One pooled model for all vegetables; vegetable-group models are a planned comparison.
