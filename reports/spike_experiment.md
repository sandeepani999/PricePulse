# Experiment B: spike warning results

```
Experiment B: can we warn that a vegetable's price will rise more than 10% within 2 weeks?

Plan fixed and approved before any result was seen (17 Dec 2026):
  Label   spike = 1 if the mean wholesale price at Dambulla in week t+2 is more than 10% above
          the mean price in week t. Both weeks must have RECORDED prices (no forward-filled values).
  Models  C0 no-skill: predicts the TRAINING spike rate for every test row
          C1 logistic regression on 3 price signals (1-week change, 4-week change,
             log price minus its 8-week mean); the 0.7% of rows with a gap in that history are
             filled with the training-set median inside the pipeline, so all models keep the same rows
          C2 gradient boosting on the price-history features (as M2 in the weather experiment)
          C3 C2 + 20 rainfall features (weather only up to 7 days before the forecast origin)
  All models are trained and scored on identical rows (checked in code).
  Metrics PR-AUC (primary), ROC-AUC, Brier score; precision, recall, F1 and confusion matrix at an
          alert threshold chosen ONLY from training data: fit on training rows whose targets end
          before the last training year, pick the F1-maximising threshold on that last year,
          refit on all training rows, apply the fixed threshold to the test period.
  Uncertainty  moving-block bootstrap over test weeks (4-week blocks, order kept inside each block,
          2,000 resamples, seed 0). Every model is scored on the SAME resampled weeks, and the
          PR-AUC difference is computed per resample. The intervals describe uncertainty about
          this test-period comparison, not a guarantee of future performance.
  Success rules  C2 useful: PR-AUC above C0 and C1 in BOTH test periods, and the 95% interval of
          (C2 - C0) above zero in both. Rain helps: C3 above C2 in both periods, with the 95%
          interval of (C3 - C2) above zero in both. Per-vegetable results are exploratory.
Run from repo root:  python -m src.models.spike_experiment
```

## Ranking quality (all models scored on the same rows)

| Test period from | n | Train spike rate | Test spike rate | PR-AUC C0 / C1 / C2 / C3 | ROC-AUC C1 / C2 / C3 | Brier C0 / C1 / C2 / C3 |
|---|---|---|---|---|---|---|
| 2023-07-01 | 473 | 34.8% | 37.2% | 0.372 / 0.469 / 0.560 / 0.593 | 0.598 / 0.675 / 0.687 | 0.234 / 0.228 / 0.235 / 0.247 |
| 2024-07-01 | 766 | 35.3% | 33.3% | 0.333 / 0.354 / 0.453 / 0.495 | 0.512 / 0.648 / 0.670 | 0.222 / 0.224 / 0.224 / 0.218 |

## PR-AUC differences with 95% block-bootstrap intervals (2000 resamples, 4-week blocks)

| Test period from | Comparison | Difference | 95% interval |
|---|---|---|---|
| 2023-07-01 | C2 - C0 | +0.188 | [+0.108, +0.256] |
| 2023-07-01 | C2 - C1 | +0.092 | [+0.023, +0.167] |
| 2023-07-01 | C3 - C2 | +0.033 | [-0.049, +0.114] |
| 2024-07-01 | C2 - C0 | +0.120 | [+0.082, +0.178] |
| 2024-07-01 | C2 - C1 | +0.099 | [+0.037, +0.156] |
| 2024-07-01 | C3 - C2 | +0.042 | [-0.012, +0.085] |

Intervals describe uncertainty about these test-period comparisons only; with two periods and several comparisons they are read cautiously.

## Alerts at the threshold chosen on training data only

| Test period from | Model | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| 2023-07-01 | C0 | 0.348 | 0.372 | 1.000 | 0.542 | 176 | 297 | 0 | 0 |
| 2023-07-01 | C1 | 0.181 | 0.372 | 1.000 | 0.542 | 176 | 297 | 0 | 0 |
| 2023-07-01 | C2 | 0.017 | 0.393 | 0.977 | 0.560 | 172 | 266 | 4 | 31 |
| 2023-07-01 | C3 | 0.020 | 0.420 | 0.847 | 0.561 | 149 | 206 | 27 | 91 |
| 2024-07-01 | C0 | 0.353 | 0.333 | 1.000 | 0.500 | 255 | 511 | 0 | 0 |
| 2024-07-01 | C1 | 0.227 | 0.332 | 0.992 | 0.498 | 253 | 509 | 2 | 2 |
| 2024-07-01 | C2 | 0.114 | 0.382 | 0.859 | 0.528 | 219 | 355 | 36 | 156 |
| 2024-07-01 | C3 | 0.002 | 0.333 | 1.000 | 0.500 | 255 | 511 | 0 | 0 |

## Pre-registered success rules

- C2 spike warning useful (beats C0 and C1 in both periods, interval vs C0 above zero in both): **PASSES**
- Rain helps (C3 beats C2 in both periods, interval above zero in both): **does not pass**

## Per vegetable (exploratory)

| Test period from | Vegetable | n | Spike rate | PR-AUC C1 | PR-AUC C2 | PR-AUC C3 |
|---|---|---|---|---|---|---|
| 2023-07-01 | Beans | 53 | 35.8% | 0.512 | 0.769 | 0.693 |
| 2023-07-01 | Big Onion (Imp) | 53 | 32.1% | 0.359 | 0.598 | 0.512 |
| 2023-07-01 | Brinjal | 53 | 41.5% | 0.539 | 0.584 | 0.706 |
| 2023-07-01 | Cabbage | 53 | 30.2% | 0.404 | 0.526 | 0.612 |
| 2023-07-01 | Carrot | 53 | 35.8% | 0.397 | 0.482 | 0.561 |
| 2023-07-01 | Potato (Local) | 49 | 26.5% | 0.456 | 0.666 | 0.446 |
| 2023-07-01 | Pumpkin | 53 | 50.9% | 0.631 | 0.602 | 0.644 |
| 2023-07-01 | Snake gourd | 53 | 35.8% | 0.454 | 0.561 | 0.674 |
| 2023-07-01 | Tomato | 53 | 45.3% | 0.695 | 0.643 | 0.716 |
| 2024-07-01 | Beans | 86 | 38.4% | 0.350 | 0.697 | 0.699 |
| 2024-07-01 | Big Onion (Imp) | 86 | 24.4% | 0.218 | 0.508 | 0.384 |
| 2024-07-01 | Brinjal | 86 | 39.5% | 0.390 | 0.551 | 0.734 |
| 2024-07-01 | Cabbage | 86 | 34.9% | 0.365 | 0.493 | 0.503 |
| 2024-07-01 | Carrot | 84 | 35.7% | 0.464 | 0.535 | 0.539 |
| 2024-07-01 | Potato (Local) | 82 | 26.8% | 0.316 | 0.320 | 0.309 |
| 2024-07-01 | Pumpkin | 86 | 34.9% | 0.406 | 0.439 | 0.518 |
| 2024-07-01 | Snake gourd | 84 | 28.6% | 0.331 | 0.429 | 0.520 |
| 2024-07-01 | Tomato | 86 | 36.0% | 0.458 | 0.448 | 0.472 |
