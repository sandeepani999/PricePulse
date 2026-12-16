# Weather experiment results

```
Weather experiment: does historical weather add predictive value beyond price history?

Plan fixed before any weather-model result was seen (approved 16 Dec 2026):
  M1 naive ("price stays the same")
  M2 gradient boosting, price-history features only
  M3 M2 + 20 rainfall features (4 areas x rain_1w, rain_4w, rain_12w, rain_12w_anom, heavy_4w)
  M4 M3 + 8 temperature features (4 areas x tmax_4w, tmin_4w)
Horizons 2 and 4 weeks; the same two development folds, embargo, hyperparameters and seed as
the baseline experiment. Weather is used only up to 7 days before each forecast origin.
Every model is trained on the same rows and scored on the same rows (asserted below).
Main comparison: M3 vs M2. Success rule: "weather helps" at a horizon only if M3 has lower
MAPE AND lower MAE than M2 in BOTH folds. DM tests are reported, with Holm correction over
the 8 comparisons (M3 vs M2 and M4 vs M2, 2 horizons, 2 folds). Per-vegetable results are exploratory.
Run from repo root:  python -m src.models.weather_experiment
```

## Errors by model (each row: all four models scored on the same observations)

| Weeks ahead | Test period from | n | M1 naive MAPE / MAE | M2 price MAPE / MAE | M3 +rain MAPE / MAE | M4 +rain+temp MAPE / MAE |
|---|---|---|---|---|---|---|
| 2 | 2023-07-01 | 475 | 27.3% / Rs 62.1 | 27.1% / Rs 71.0 | 28.4% / Rs 81.2 | 27.3% / Rs 77.8 |
| 2 | 2024-07-01 | 770 | 26.5% / Rs 56.5 | 24.7% / Rs 55.2 | 23.8% / Rs 56.5 | 23.6% / Rs 54.9 |
| 4 | 2023-07-01 | 475 | 44.0% / Rs 93.1 | 36.9% / Rs 91.7 | 36.9% / Rs 103.0 | 34.9% / Rs 98.6 |
| 4 | 2024-07-01 | 761 | 38.0% / Rs 77.7 | 30.1% / Rs 67.0 | 29.5% / Rs 68.9 | 28.8% / Rs 65.4 |

## Diebold-Mariano tests against M2 (negative t = weather model better)

| Weeks ahead | Test period from | Comparison | Loss | t | p | Holm p (8 comparisons) |
|---|---|---|---|---|---|---|
| 2 | 2023-07-01 | M3 vs M2 | % error | 0.79 | 0.433 | 1.000 |
| 2 | 2023-07-01 | M3 vs M2 | Rs error | 2.07 | 0.044 | 0.351 |
| 2 | 2023-07-01 | M4 vs M2 | % error | 0.13 | 0.897 | 1.000 |
| 2 | 2023-07-01 | M4 vs M2 | Rs error | 1.54 | 0.129 | 0.772 |
| 2 | 2024-07-01 | M3 vs M2 | % error | -1.52 | 0.131 | 0.926 |
| 2 | 2024-07-01 | M3 vs M2 | Rs error | 1.66 | 0.102 | 0.711 |
| 2 | 2024-07-01 | M4 vs M2 | % error | -1.59 | 0.116 | 0.926 |
| 2 | 2024-07-01 | M4 vs M2 | Rs error | -0.21 | 0.834 | 1.000 |
| 4 | 2023-07-01 | M3 vs M2 | % error | 0.01 | 0.995 | 1.000 |
| 4 | 2023-07-01 | M3 vs M2 | Rs error | 1.25 | 0.219 | 1.000 |
| 4 | 2023-07-01 | M4 vs M2 | % error | -0.56 | 0.576 | 1.000 |
| 4 | 2023-07-01 | M4 vs M2 | Rs error | 0.96 | 0.340 | 1.000 |
| 4 | 2024-07-01 | M3 vs M2 | % error | -0.54 | 0.591 | 1.000 |
| 4 | 2024-07-01 | M3 vs M2 | Rs error | 0.76 | 0.449 | 1.000 |
| 4 | 2024-07-01 | M4 vs M2 | % error | -1.15 | 0.254 | 1.000 |
| 4 | 2024-07-01 | M4 vs M2 | Rs error | -0.77 | 0.441 | 1.000 |

## Pre-registered success rule

Weather helps at a horizon only if the model has lower MAPE AND lower MAE than M2 in BOTH test periods.

- 2 weeks: M3 (rain) does not pass; M4 (rain + temperature) does not pass
- 4 weeks: M3 (rain) does not pass; M4 (rain + temperature) does not pass

## Per vegetable, MAPE (exploratory, no significance claimed)

| Weeks ahead | Test period from | Vegetable | n | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|---|---|
| 2 | 2023-07-01 | Beans | 53 | 29.6% | 23.9% | 32.9% | 30.5% |
| 2 | 2023-07-01 | Big Onion (Imp) | 53 | 16.4% | 25.1% | 27.4% | 26.7% |
| 2 | 2023-07-01 | Brinjal | 53 | 30.4% | 27.1% | 28.7% | 27.3% |
| 2 | 2023-07-01 | Cabbage | 53 | 25.9% | 30.8% | 29.8% | 27.3% |
| 2 | 2023-07-01 | Carrot | 53 | 29.8% | 28.1% | 26.6% | 24.4% |
| 2 | 2023-07-01 | Potato (Local) | 51 | 10.2% | 11.3% | 13.9% | 14.4% |
| 2 | 2023-07-01 | Pumpkin | 53 | 27.7% | 28.3% | 27.2% | 25.1% |
| 2 | 2023-07-01 | Snake gourd | 53 | 26.1% | 23.1% | 25.2% | 25.6% |
| 2 | 2023-07-01 | Tomato | 53 | 48.5% | 45.6% | 43.2% | 43.6% |
| 2 | 2024-07-01 | Beans | 86 | 32.6% | 26.5% | 28.7% | 27.0% |
| 2 | 2024-07-01 | Big Onion (Imp) | 86 | 12.4% | 13.4% | 13.3% | 13.5% |
| 2 | 2024-07-01 | Brinjal | 86 | 42.6% | 33.4% | 27.5% | 29.2% |
| 2 | 2024-07-01 | Cabbage | 86 | 24.8% | 21.6% | 20.2% | 20.7% |
| 2 | 2024-07-01 | Carrot | 85 | 27.6% | 27.5% | 28.1% | 28.9% |
| 2 | 2024-07-01 | Potato (Local) | 84 | 11.6% | 13.4% | 14.4% | 13.4% |
| 2 | 2024-07-01 | Pumpkin | 86 | 23.4% | 24.6% | 24.0% | 23.7% |
| 2 | 2024-07-01 | Snake gourd | 85 | 23.1% | 20.1% | 20.4% | 19.4% |
| 2 | 2024-07-01 | Tomato | 86 | 39.7% | 41.4% | 37.7% | 36.8% |
| 4 | 2023-07-01 | Beans | 53 | 42.0% | 28.8% | 39.9% | 40.5% |
| 4 | 2023-07-01 | Big Onion (Imp) | 53 | 25.0% | 33.9% | 35.9% | 32.7% |
| 4 | 2023-07-01 | Brinjal | 53 | 46.1% | 33.2% | 35.2% | 32.0% |
| 4 | 2023-07-01 | Cabbage | 53 | 45.2% | 48.4% | 37.4% | 38.6% |
| 4 | 2023-07-01 | Carrot | 53 | 53.6% | 38.8% | 30.6% | 31.9% |
| 4 | 2023-07-01 | Potato (Local) | 51 | 13.9% | 17.0% | 19.2% | 17.9% |
| 4 | 2023-07-01 | Pumpkin | 53 | 43.7% | 35.3% | 36.8% | 32.5% |
| 4 | 2023-07-01 | Snake gourd | 53 | 43.5% | 31.4% | 37.3% | 29.3% |
| 4 | 2023-07-01 | Tomato | 53 | 81.6% | 64.8% | 59.4% | 57.8% |
| 4 | 2024-07-01 | Beans | 85 | 41.3% | 28.1% | 28.5% | 28.1% |
| 4 | 2024-07-01 | Big Onion (Imp) | 85 | 14.9% | 14.8% | 18.0% | 19.3% |
| 4 | 2024-07-01 | Brinjal | 85 | 54.5% | 33.8% | 32.5% | 29.4% |
| 4 | 2024-07-01 | Cabbage | 85 | 36.7% | 29.3% | 29.0% | 28.1% |
| 4 | 2024-07-01 | Carrot | 84 | 42.5% | 35.8% | 37.7% | 36.9% |
| 4 | 2024-07-01 | Potato (Local) | 83 | 17.2% | 17.1% | 17.1% | 15.8% |
| 4 | 2024-07-01 | Pumpkin | 85 | 35.5% | 34.6% | 32.4% | 34.4% |
| 4 | 2024-07-01 | Snake gourd | 84 | 34.4% | 27.2% | 25.4% | 25.2% |
| 4 | 2024-07-01 | Tomato | 85 | 64.4% | 49.4% | 44.5% | 41.3% |
