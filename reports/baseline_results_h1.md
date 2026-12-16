# Baseline experiment results: 1 week(s) ahead

PricePulse baseline experiment: does a price-history model beat naive forecasts?
Task: weekly mean WHOLESALE price at Dambulla, h weeks ahead (origin = end of week t,
target = mean of week t+h), for h in 1, 2, 4 (2 = primary). Two chronological folds, 6-month embargo, fixed hyperparameters,
training restricted to observed (not forward-filled) targets.
Run from repo root:  python -m src.models.baseline_experiment [--horizons 1 2 4]

## Test origins 2023-07-01 to 2024-06-30 (train targets <= 2022-12-31; train n=2795, test n=475)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 17.8% | 42.6 |
| Seasonal naive | 54.6% | 115.8 |
| Gradient boosting | 18.2% | 50.7 |

Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):

| Loss | Variance estimator | t | p |
|---|---|---|---|
| APE | DM rectangular h-1 + HLN (primary) | 0.54 | 0.590 |
| APE | Newey-West Bartlett lag 2 (robustness) | 0.54 | 0.593 |
| APE | Newey-West Bartlett lag 4 (robustness) | 0.49 | 0.627 |
| AE | DM rectangular h-1 + HLN (primary) | 2.62 | 0.012 |
| AE | Newey-West Bartlett lag 2 (robustness) | 1.97 | 0.054 |
| AE | Newey-West Bartlett lag 4 (robustness) | 1.64 | 0.106 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 53 | 21.3% | 19.8% | 0.492 | 1.000 | 36% |
| Big Onion (Imp) | 53 | 10.6% | 15.9% | 0.001 | 0.011 | 25% |
| Brinjal | 53 | 21.3% | 19.8% | 0.444 | 1.000 | 30% |
| Cabbage | 53 | 18.0% | 18.7% | 0.735 | 1.000 | 34% |
| Carrot | 53 | 19.1% | 21.0% | 0.367 | 1.000 | 32% |
| Potato (Local) | 51 | 7.9% | 7.9% | 0.967 | 1.000 | 20% |
| Pumpkin | 53 | 15.0% | 15.4% | 0.765 | 1.000 | 34% |
| Snake gourd | 53 | 16.0% | 15.0% | 0.443 | 1.000 | 28% |
| Tomato | 53 | 30.8% | 30.3% | 0.888 | 1.000 | 42% |

## Test origins 2024-07-01 to 2026-02-22 (train targets <= 2023-12-31; train n=3269, test n=770)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 18.1% | 40.2 |
| Seasonal naive | 57.3% | 107.4 |
| Gradient boosting | 18.1% | 41.2 |

Diebold-Mariano, GB vs naive, pooled weekly loss (negative t = GB better):

| Loss | Variance estimator | t | p |
|---|---|---|---|
| APE | DM rectangular h-1 + HLN (primary) | -0.04 | 0.967 |
| APE | Newey-West Bartlett lag 2 (robustness) | -0.04 | 0.967 |
| APE | Newey-West Bartlett lag 4 (robustness) | -0.05 | 0.963 |
| AE | DM rectangular h-1 + HLN (primary) | 0.64 | 0.526 |
| AE | Newey-West Bartlett lag 2 (robustness) | 0.60 | 0.548 |
| AE | Newey-West Bartlett lag 4 (robustness) | 0.60 | 0.548 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 86 | 23.0% | 20.4% | 0.113 | 0.776 | 37% |
| Big Onion (Imp) | 86 | 9.5% | 10.7% | 0.111 | 0.776 | 23% |
| Brinjal | 86 | 24.7% | 22.4% | 0.173 | 0.865 | 36% |
| Cabbage | 86 | 16.5% | 15.9% | 0.442 | 1.000 | 33% |
| Carrot | 85 | 20.4% | 22.7% | 0.094 | 0.755 | 34% |
| Potato (Local) | 84 | 8.4% | 10.0% | 0.017 | 0.150 | 15% |
| Pumpkin | 86 | 16.2% | 16.8% | 0.559 | 1.000 | 31% |
| Snake gourd | 85 | 16.6% | 16.6% | 0.985 | 1.000 | 28% |
| Tomato | 86 | 27.2% | 27.5% | 0.854 | 1.000 | 29% |
