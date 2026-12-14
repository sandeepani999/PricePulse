# Baseline experiment results: 4 week(s) ahead

PricePulse baseline experiment: does a price-history model beat naive forecasts?
Task: weekly mean WHOLESALE price at Dambulla, h weeks ahead (origin = end of week t,
target = mean of week t+h), for h in 1, 2, 4 (2 = primary). Two chronological folds, 6-month embargo, fixed hyperparameters,
training restricted to observed (not forward-filled) targets.
Run from repo root:  python -m src.models.baseline_experiment [--horizons 1 2 4]

## Test origins 2023-07-01 to 2024-06-30 (train targets <= 2022-12-31; train n=2759, test n=475)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 44.0% | 93.1 |
| Seasonal naive | 54.1% | 115.6 |
| Gradient boosting | 36.9% | 91.7 |

Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):

| Loss | Variance estimator | t | p |
|---|---|---|---|
| APE | DM rectangular h-1 + HLN (primary) | -1.25 | 0.216 |
| APE | Newey-West Bartlett lag 2 (robustness) | -1.77 | 0.082 |
| APE | Newey-West Bartlett lag 4 (robustness) | -1.54 | 0.130 |
| AE | DM rectangular h-1 + HLN (primary) | -0.13 | 0.893 |
| AE | Newey-West Bartlett lag 2 (robustness) | -0.19 | 0.853 |
| AE | Newey-West Bartlett lag 4 (robustness) | -0.16 | 0.870 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 53 | 42.0% | 28.8% | 0.404 | 1.000 | 45% |
| Big Onion (Imp) | 53 | 25.0% | 33.9% | 0.228 | 1.000 | 42% |
| Brinjal | 53 | 46.1% | 33.2% | 0.334 | 1.000 | 45% |
| Cabbage | 53 | 45.2% | 48.3% | 0.826 | 1.000 | 45% |
| Carrot | 53 | 53.6% | 38.8% | 0.251 | 1.000 | 40% |
| Potato (Local) | 51 | 13.9% | 17.0% | 0.361 | 1.000 | 29% |
| Pumpkin | 53 | 43.7% | 35.3% | 0.176 | 1.000 | 45% |
| Snake gourd | 53 | 43.5% | 31.4% | 0.063 | 0.571 | 47% |
| Tomato | 53 | 81.6% | 65.1% | 0.442 | 1.000 | 47% |

## Test origins 2024-07-01 to 2026-02-22 (train targets <= 2023-12-31; train n=3233, test n=761)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 38.0% | 77.7 |
| Seasonal naive | 58.1% | 108.1 |
| Gradient boosting | 30.1% | 67.0 |

Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):

| Loss | Variance estimator | t | p |
|---|---|---|---|
| APE | DM rectangular h-1 + HLN (primary) | -2.63 | 0.010 |
| APE | Newey-West Bartlett lag 2 (robustness) | -3.44 | 0.001 |
| APE | Newey-West Bartlett lag 4 (robustness) | -3.10 | 0.003 |
| AE | DM rectangular h-1 + HLN (primary) | -1.93 | 0.057 |
| AE | Newey-West Bartlett lag 2 (robustness) | -2.54 | 0.013 |
| AE | Newey-West Bartlett lag 4 (robustness) | -2.27 | 0.026 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 85 | 41.3% | 28.1% | 0.013 | 0.114 | 42% |
| Big Onion (Imp) | 85 | 14.9% | 14.8% | 0.984 | 1.000 | 26% |
| Brinjal | 85 | 54.5% | 33.8% | 0.085 | 0.598 | 40% |
| Cabbage | 85 | 36.7% | 29.4% | 0.046 | 0.369 | 34% |
| Carrot | 84 | 42.5% | 35.8% | 0.174 | 1.000 | 38% |
| Potato (Local) | 83 | 17.2% | 17.1% | 0.970 | 1.000 | 33% |
| Pumpkin | 85 | 35.5% | 34.6% | 0.873 | 1.000 | 39% |
| Snake gourd | 84 | 34.4% | 27.2% | 0.222 | 1.000 | 43% |
| Tomato | 85 | 64.4% | 49.4% | 0.236 | 1.000 | 41% |
