# Baseline experiment results: 2 week(s) ahead

PricePulse baseline experiment: does a price-history model beat naive forecasts?
Task: weekly mean WHOLESALE price at Dambulla, h weeks ahead (origin = end of week t,
target = mean of week t+h), for h in 1, 2, 4 (2 = primary). Two chronological folds, 6-month embargo, fixed hyperparameters,
training restricted to observed (not forward-filled) targets.
Run from repo root:  python -m src.models.baseline_experiment [--horizons 1 2 4]

## Test origins 2023-07-01 to 2024-06-30 (train targets <= 2022-12-31; train n=2777, test n=475)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 27.3% | 62.1 |
| Seasonal naive | 54.5% | 115.5 |
| Gradient boosting | 27.1% | 71.0 |

Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):

| Loss | Variance estimator | t | p |
|---|---|---|---|
| APE | DM rectangular h-1 + HLN (primary) | -0.09 | 0.929 |
| APE | Newey-West Bartlett lag 2 (robustness) | -0.10 | 0.924 |
| APE | Newey-West Bartlett lag 4 (robustness) | -0.09 | 0.929 |
| AE | DM rectangular h-1 + HLN (primary) | 1.50 | 0.139 |
| AE | Newey-West Bartlett lag 2 (robustness) | 1.56 | 0.124 |
| AE | Newey-West Bartlett lag 4 (robustness) | 1.31 | 0.195 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 53 | 29.6% | 23.9% | 0.239 | 1.000 | 36% |
| Big Onion (Imp) | 53 | 16.4% | 25.1% | 0.041 | 0.370 | 32% |
| Brinjal | 53 | 30.4% | 27.1% | 0.532 | 1.000 | 42% |
| Cabbage | 53 | 25.9% | 30.8% | 0.328 | 1.000 | 30% |
| Carrot | 53 | 29.8% | 28.1% | 0.683 | 1.000 | 36% |
| Potato (Local) | 51 | 10.2% | 11.3% | 0.522 | 1.000 | 25% |
| Pumpkin | 53 | 27.7% | 28.3% | 0.870 | 1.000 | 51% |
| Snake gourd | 53 | 26.1% | 23.1% | 0.284 | 1.000 | 36% |
| Tomato | 53 | 48.5% | 45.6% | 0.693 | 1.000 | 45% |

## Test origins 2024-07-01 to 2026-02-22 (train targets <= 2023-12-31; train n=3251, test n=770)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 26.5% | 56.5 |
| Seasonal naive | 57.6% | 107.7 |
| Gradient boosting | 24.7% | 55.2 |

Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):

| Loss | Variance estimator | t | p |
|---|---|---|---|
| APE | DM rectangular h-1 + HLN (primary) | -1.90 | 0.061 |
| APE | Newey-West Bartlett lag 2 (robustness) | -2.08 | 0.041 |
| APE | Newey-West Bartlett lag 4 (robustness) | -2.16 | 0.034 |
| AE | DM rectangular h-1 + HLN (primary) | -0.53 | 0.596 |
| AE | Newey-West Bartlett lag 2 (robustness) | -0.58 | 0.562 |
| AE | Newey-West Bartlett lag 4 (robustness) | -0.56 | 0.579 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 86 | 32.6% | 26.5% | 0.057 | 0.516 | 38% |
| Big Onion (Imp) | 86 | 12.4% | 13.4% | 0.404 | 1.000 | 24% |
| Brinjal | 86 | 42.6% | 33.4% | 0.071 | 0.570 | 40% |
| Cabbage | 86 | 24.8% | 21.6% | 0.094 | 0.659 | 35% |
| Carrot | 85 | 27.6% | 27.5% | 0.986 | 1.000 | 36% |
| Potato (Local) | 84 | 11.6% | 13.4% | 0.185 | 0.990 | 26% |
| Pumpkin | 86 | 23.4% | 24.6% | 0.580 | 1.000 | 35% |
| Snake gourd | 85 | 23.1% | 20.1% | 0.165 | 0.990 | 28% |
| Tomato | 86 | 39.7% | 41.4% | 0.611 | 1.000 | 36% |
