# Baseline experiment results

PricePulse baseline experiment: does a price-history model beat naive forecasts?
Task: weekly mean WHOLESALE price at Dambulla, H=2 weeks ahead (origin = end of week t,
target = mean of week t+2). Two chronological folds, 6-month embargo, fixed hyperparameters.
Run from repo root:  python -m src.models.baseline_experiment

## Test origins 2023-07-01 to 2024-06-30 (train targets <= 2022-12-31; train n=2849, test n=475)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 27.3% | 62.1 |
| Seasonal naive | 54.5% | 115.5 |
| Gradient boosting | 26.8% | 71.6 |

Diebold-Mariano, GB vs naive, pooled weekly APE (negative t = GB better):

| NW lag | t | p |
|---|---|---|
| 1 (h-1, primary) | -0.26 | 0.794 |
| 2 | -0.23 | 0.818 |
| 4 | -0.20 | 0.840 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 53 | 29.6% | 23.3% | 0.169 | 1.000 | 36% |
| Big Onion (Imp) | 53 | 16.4% | 25.3% | 0.005 | 0.048 | 32% |
| Brinjal | 53 | 30.4% | 28.1% | 0.601 | 1.000 | 42% |
| Cabbage | 53 | 25.9% | 30.5% | 0.319 | 1.000 | 30% |
| Carrot | 53 | 29.8% | 27.5% | 0.533 | 1.000 | 36% |
| Potato (Local) | 51 | 10.2% | 12.7% | 0.101 | 0.812 | 25% |
| Pumpkin | 53 | 27.7% | 27.7% | 0.998 | 1.000 | 51% |
| Snake gourd | 53 | 26.1% | 24.5% | 0.529 | 1.000 | 36% |
| Tomato | 53 | 48.5% | 41.4% | 0.226 | 1.000 | 45% |

## Test origins 2024-07-01 to 2026-02-22 (train targets <= 2023-12-31; train n=3326, test n=770)

| Model | MAPE | MAE (Rs) |
|---|---|---|
| Naive (no change) | 26.5% | 56.5 |
| Seasonal naive | 57.6% | 107.7 |
| Gradient boosting | 24.6% | 55.4 |

Diebold-Mariano, GB vs naive, pooled weekly APE (negative t = GB better):

| NW lag | t | p |
|---|---|---|
| 1 (h-1, primary) | -1.98 | 0.050 |
| 2 | -1.89 | 0.063 |
| 4 | -1.87 | 0.065 |

Per vegetable (per-vegetable p-values are exploratory; Holm-adjusted for 9 comparisons):

| Vegetable | n | Naive MAPE | GB MAPE | DM p | Holm p | Weeks with >10% rise |
|---|---|---|---|---|---|---|
| Beans | 86 | 32.6% | 26.6% | 0.036 | 0.320 | 38% |
| Big Onion (Imp) | 86 | 12.4% | 13.4% | 0.340 | 1.000 | 24% |
| Brinjal | 86 | 42.6% | 32.3% | 0.042 | 0.338 | 40% |
| Cabbage | 86 | 24.8% | 21.9% | 0.096 | 0.675 | 35% |
| Carrot | 85 | 27.6% | 27.6% | 0.989 | 1.000 | 36% |
| Potato (Local) | 84 | 11.6% | 13.0% | 0.170 | 1.000 | 26% |
| Pumpkin | 86 | 23.4% | 23.9% | 0.817 | 1.000 | 35% |
| Snake gourd | 85 | 23.1% | 21.4% | 0.419 | 1.000 | 28% |
| Tomato | 86 | 39.7% | 41.4% | 0.536 | 1.000 | 36% |
