# Review log

## Review 2 (implementation review, 14 Dec 2026)

| # | Area | Problem found | Fix | Effect on results |
|---|---|---|---|---|
| 1 | Diebold-Mariano | Primary test used Newey-West **Bartlett** weights with lag h-1 = 1. Bartlett gives the lag-1 autocovariance weight 0.5, so for an MA(1) loss differential the variance is understated and p-values are too small. The measured lag-1 autocorrelation of the loss differential was 0.55 and 0.34, so this mattered. | Primary test is now the original DM estimator (rectangular weights to h-1) with the Harvey-Leybourne-Newbold correction. Bartlett lags 2 and 4 kept as robustness checks. | Fold 2 APE p: 0.050 -> 0.060 (with training fix below). |
| 2 | Loss function | Significance was tested on APE only, although fold 1 showed GB worse in MAE. | DM now reported for both APE and absolute error. | AE loss: no improvement in either fold (p = 0.14 with GB worse; p = 0.59). |
| 3 | Training targets | 1.8% of training rows (79/4361) had a forward-filled target, i.e. a copy of an earlier price, which teaches the model "no change". Scoring already excluded these. | Training restricted to observed targets. | Small: fold 2 GB MAPE 24.6% -> 24.7%, fold 1 26.8% -> 27.1%. |
| 4 | Leakage test | The old test truncated the already-built weekly series, so leakage in resampling or filling would not be detected. | Test now truncates the raw daily data at 3 dates and rebuilds the full pipeline. | Passes: no leakage found. |
| 5 | Test-set reuse | The same two folds have been examined repeatedly; further model choices made on them would overfit to them. | Folds renamed development folds; Mar-Dec 2026 CBSL data reserved as a one-time final holdout (README). | Procedure only. |
| 6 | Seasonality feature | Week-of-year encoded with period 52, but 9 target weeks are ISO week 53. | Period changed to 365.25/7 = 52.1775. | Negligible. |
| 7 | Reproducibility | Package versions unpinned; no data checksum; duplicate audit report. | Exact versions pinned; SHA-256 of raw CSV added; duplicate removed. | Results reproduce exactly from a clean copy. |

Checked and found correct: forecast origin and target alignment, causal forward-fill, lag and rolling features, embargo assertion, no gaps in the weekly DM series, zero prices treated as missing, fixed random seed (early stopping is off for n < 10,000).

Remaining known limitations: one pooled model for all vegetables; MAPE favours under-prediction (MAE and MAPE both reported); data ends 2026-03-10.

## Change 3 (14 Dec 2026): horizon comparison
Experiment now runs at 1, 2 and 4 weeks ahead (`--horizons`). Outputs renamed to `baseline_results_h{h}.md` / `baseline_per_vegetable_h{h}.csv`; summary in `horizon_comparison.md`. Finding: model gain over naive increases with horizon (4 weeks: +7.0 and +7.9 MAPE points; DM p = 0.22 and 0.010).

## Change 4 (15 Dec 2026): library-version sensitivity
Re-running the experiment with scikit-learn 1.7.2 instead of 1.9.1 changed the gradient-boosting results slightly (same data, code and random seed). The 2-week, Jul 2024 to Feb 2026 DM p-value (APE) moved from 0.060 to 0.035; the conclusions (no reliable gain at 1 to 2 weeks, clear gain at 4 weeks in the newer period, no rupee-error gain at 2 weeks) did not change. Lessons: borderline p-values are not treated as evidence either way, and reported numbers are regenerated in one recorded environment (`requirements-lock.txt`). All reported numbers were then regenerated on the author's machine (Python 3.13.14, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1); differences from the 1.9.1 run were in the third decimal of p-values only (e.g. 0.060 to 0.061).

## Change 5 (16 Dec 2026): weather experiment (A)
- Added `src/data/download_weather.py` (ERA5 via Open-Meteo, 4 areas, 2016-01-01 to 2026-03-10, 3,722 days each, no missing rainfall) and `src/features/weather.py` (weekly features with a 7-day availability delay).
- Bug caught by the new tests before any experiment: the rain-versus-normal feature was computed only over the requested dates, so its value depended on which dates were asked for. Fixed by computing on a fixed weekly grid over all weather data.
- Bug in the experiment's same-rows check: it compared pandas objects by identity, which passed by accident under pandas 2 and raised an error under pandas 3. Replaced with an explicit comparison of (origin, vegetable) pairs.
- Plan and success rule fixed and approved before results were seen. Result: no weather model passes at 2 or 4 weeks; no Holm-adjusted p below 0.35. Official numbers regenerated on the author's machine (pandas 3.1.2, scikit-learn 1.10.0).

## Change 6 (17 Dec 2026): spike-warning experiment (B)
- Plan approved with the reviewer's clarifications before any result: C0 uses the TRAINING spike rate; the bootstrap keeps order inside 4-week blocks, uses the same resampled weeks for every model and computes the PR-AUC difference per resample; the alert threshold is chosen inside the training data only and never changed afterwards; the label uses recorded (not forward-filled) prices in both weeks; rain features keep the 7-day delay.
- Issue found by the tests before the run: 29 of 4,239 rows (0.7%) have a gap in the 8-week price history, which logistic regression (C1) cannot handle. To keep identical rows for all models, C1 fills these gaps with the training-set median inside its pipeline. Gradient boosting handles them natively.
- New tests: label from recorded prices only and matches a manual calculation; C0 equals the training rate; the threshold does not change when every test label is flipped; rain features ignore a storm inside the 7-day delay; bootstrap blocks keep their order.
- Result (author's machine): C2 passes, rain does not, and the F1-chosen threshold gives alerts in most weeks (precision about 0.38). Reported as is.

## Change 7 (17 Dec 2026): alert-policy experiment
- Plan approved with the reviewer's changes before any result: expanding-window (not rotating) calibration validation over the 4 validation quarters; isotonic only with at least 50 spikes and 50 non-spikes in every fit; threshold needs at least 10 validation alerts, otherwise a weekly top-20% fallback (2 of 9 vegetables, ties alphabetical); the 10-alert minimum applies to validation only; calibration and usefulness judged separately; comparison with the original C2.
- Before the official run, the script was run once with its output discarded, only to confirm it completed; results stayed unopened until the author's run.
- Branch problem: `feature/alert-policy` was first created from a `main` that did not yet include the spike experiment (the PR had been pushed but not merged). Fixed by merging the PR and then `git merge main` into the branch.
- Result: neither rule passes. Diagnosis: the probability scale shifted between validation and the second test period. The weekly top-20% ranking rule looked good in both periods but was secondary and seen after the results, so it is pre-registered for the final holdout instead of being claimed.

