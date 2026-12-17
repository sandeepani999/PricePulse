# Holdout evaluation: DRY RUN on development data (mechanics check, not the holdout test)

Models trained once on targets up to 2025-03-09; forecast origins from 2025-03-16. 51 forecast weeks, 455 vegetable-weeks, 144 spikes (31.6%).

## H1 (primary): weekly top-2 spike-risk ranking

| Precision | Recall | Lift (95% interval) | Alerts / veg / month | False alarms / veg / month | Missed spikes / veg / month | Verdict |
|---|---|---|---|---|---|---|
| 0.430 | 0.299 | +0.114 [+0.024, +0.192] | 0.94 | 0.54 | 0.95 | **PASSES** |

## H2: C2 spike-risk ranking vs no skill

| PR-AUC C0 | PR-AUC C1 (reported only) | PR-AUC C2 | C2 - C0 (95% interval) | Verdict |
|---|---|---|---|---|
| 0.316 | 0.342 | 0.407 | +0.091 [+0.048, +0.163] | **PASSES** |

## H3: 4-week price forecast vs naive (2 weeks reported only)

| Weeks ahead | Forecast weeks | n | Naive MAPE / MAE | M2 MAPE / MAE | Verdict |
|---|---|---|---|---|---|
| 2 | 51 | 457 | 25.8% / Rs 58.9 | 24.6% / Rs 54.8 | **reported only** |
| 4 | 49 | 439 | 36.5% / Rs 78.8 | 31.1% / Rs 68.4 | **PASSES** |

Bootstrap: 4-week blocks of whole weeks, 2000 resamples (2000 usable), seed 0; H1 and H2 on the same resamples. All results are preliminary: the holdout is small. Each hypothesis is reported independently.

## Per vegetable (exploratory)

| Vegetable | n | Spike rate | Top-2 alerts | Top-2 precision | PR-AUC C2 |
|---|---|---|---|---|---|
| Beans | 51 | 35.3% | 8 | 0.750 | 0.705 |
| Big Onion (Imp) | 51 | 23.5% | 20 | 0.250 | 0.371 |
| Brinjal | 51 | 37.3% | 15 | 0.600 | 0.522 |
| Cabbage | 51 | 29.4% | 7 | 0.429 | 0.396 |
| Carrot | 49 | 36.7% | 5 | 0.800 | 0.633 |
| Potato (Local) | 51 | 21.6% | 21 | 0.333 | 0.323 |
| Pumpkin | 51 | 37.3% | 12 | 0.417 | 0.363 |
| Snake gourd | 49 | 28.6% | 0 | nan | 0.494 |
| Tomato | 51 | 35.3% | 12 | 0.333 | 0.429 |
