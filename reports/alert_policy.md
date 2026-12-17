# Alert-policy experiment results

```
Alert-policy experiment: can C2's spike-risk ranking become useful yes/no alerts?

Plan approved before any result was seen (17 Dec 2026). Horizon 2 weeks, spike = rise > 10%,
model C2 (price history only, no rainfall).

Per fold, the validation year = the last 52 weeks of training origins. Everything is chosen there:
  * Model: C2 trained on rows whose targets end before the validation year. Not refitted afterwards,
    so the calibration matches the model it was fitted for. Its PR-AUC is reported next to the
    original C2 (refitted on all training rows) to show the cost of using one less year.
  * Calibration: none / Platt / isotonic, chosen by expanding-window validation over the 4 quarters
    of the validation year (fit Q1 -> score Q2; fit Q1-2 -> Q3; fit Q1-3 -> Q4), lowest mean Brier.
    Isotonic is eligible only if every fit set has at least 50 spikes and 50 non-spikes.
    The chosen method is then fitted on the whole validation year.
  * Primary alert rule: on the out-of-sample calibrated probabilities from that expanding-window
    validation (Q2-Q4), the threshold with the highest recall whose precision is at least 0.50 and
    that gives at least 10 alerts. If none exists, fallback: each forecast week, alert on the top 20%
    of the vegetables by risk (k = round(0.2 x vegetables that week), at least 1; ties broken by
    vegetable name).
  * Secondary rules (comparison only, also fixed on validation): F1-maximising threshold, weekly
    top-20% budget, alert always; plus the original C2 from Experiment B.
The two development test periods are used once, to score the fixed policy.
Success rules: calibration helps if the calibrated Brier score is below the uncalibrated score of
the same model in BOTH periods. The alert policy is useful if in BOTH periods: the 95% block-bootstrap
interval of lift (precision minus test spike rate) is above zero, recall >= 0.25, and mean alerts
per vegetable per month <= 2. Calibration and usefulness are judged separately.
Run from repo root:  python -m src.models.alert_policy
```

## Decisions fixed on validation data (before scoring the test periods)

| Test period from | Method | Validation Brier (Q2-Q4) | Isotonic eligible | Fit-set spikes / non-spikes | Chosen |
|---|---|---|---|---|---|
| 2023-07-01 | none | 0.3149 | True | [(32, 89), (89, 149), (124, 231)] |  |
| 2023-07-01 | platt | 0.2333 | True | [(32, 89), (89, 149), (124, 231)] | yes |
| 2023-07-01 | isotonic | 0.2363 | False | [(32, 89), (89, 149), (124, 231)] |  |
| 2024-07-01 | none | 0.2522 | True | [(30, 93), (82, 158), (112, 243)] | yes |
| 2024-07-01 | platt | 0.2646 | True | [(30, 93), (82, 158), (112, 243)] |  |
| 2024-07-01 | isotonic | 0.2566 | False | [(30, 93), (82, 158), (112, 243)] |  |

| Test period from | Calibration | Primary rule | Primary threshold | F1 threshold |
|---|---|---|---|---|
| 2023-07-01 | platt | precision >= 0.50 threshold | 0.393 | 0.233 |
| 2024-07-01 | none | precision >= 0.50 threshold | 0.114 | 0.114 |

## Ranking and calibration on the test periods

| Test period from | Spike rate | PR-AUC original C2 | PR-AUC policy model | Brier original C2 | Brier uncalibrated | Brier calibrated |
|---|---|---|---|---|---|---|
| 2023-07-01 | 37.2% | 0.560 | 0.550 | 0.2355 | 0.2740 | 0.2129 |
| 2024-07-01 | 33.3% | 0.453 | 0.409 | 0.2236 | 0.2433 | 0.2433 |

Reliability (calibrated probabilities):

| Test period from | Probability bin | n | Mean predicted | Actual spike rate |
|---|---|---|---|---|
| 2023-07-01 | (-0.001, 0.2] | 42 | 0.167 | 0.190 |
| 2023-07-01 | (0.2, 0.4] | 216 | 0.308 | 0.282 |
| 2023-07-01 | (0.4, 0.6] | 169 | 0.489 | 0.467 |
| 2023-07-01 | (0.6, 0.8] | 44 | 0.669 | 0.591 |
| 2023-07-01 | (0.8, 1.0] | 2 | 0.811 | 1.000 |
| 2024-07-01 | (-0.001, 0.2] | 336 | 0.099 | 0.256 |
| 2024-07-01 | (0.2, 0.4] | 196 | 0.289 | 0.367 |
| 2024-07-01 | (0.4, 0.6] | 136 | 0.494 | 0.382 |
| 2024-07-01 | (0.6, 0.8] | 81 | 0.682 | 0.457 |
| 2024-07-01 | (0.8, 1.0] | 17 | 0.861 | 0.471 |

## Alert rules on the test periods

| Test period from | Rule | Precision | Recall | Lift (95% interval) | Alerts / veg / month | False alarms / veg / month | Missed spikes / veg / month | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-07-01 | PRIMARY: precision >= 0.50 threshold | 0.500 | 0.619 | +0.128 [+0.074, +0.189] | 1.98 | 0.99 | 0.61 | 109 | 109 | 67 | 188 |
| 2023-07-01 | F1 threshold (calibrated) | 0.405 | 0.926 | +0.033 [+0.008, +0.065] | 3.65 | 2.17 | 0.12 | 163 | 239 | 13 | 58 |
| 2023-07-01 | Weekly top 20% | 0.481 | 0.290 | +0.109 [+0.034, +0.200] | 0.96 | 0.50 | 1.14 | 51 | 55 | 125 | 242 |
| 2023-07-01 | Alert always | 0.372 | 1.000 | +0.000 [+0.000, +0.000] | 4.30 | 2.70 | 0.00 | 176 | 297 | 0 | 0 |
| 2023-07-01 | Original C2 (Experiment B) | 0.393 | 0.977 | +0.021 [+0.006, +0.034] | 3.98 | 2.42 | 0.04 | 172 | 266 | 4 | 31 |
| 2024-07-01 | PRIMARY: precision >= 0.50 threshold | 0.355 | 0.788 | +0.022 [+0.003, +0.045] | 3.17 | 2.04 | 0.30 | 201 | 365 | 54 | 146 |
| 2024-07-01 | F1 threshold (calibrated) | 0.355 | 0.788 | +0.022 [+0.002, +0.045] | 3.17 | 2.04 | 0.30 | 201 | 365 | 54 | 146 |
| 2024-07-01 | Weekly top 20% | 0.418 | 0.278 | +0.085 [+0.024, +0.152] | 0.95 | 0.55 | 1.03 | 71 | 99 | 184 | 412 |
| 2024-07-01 | Alert always | 0.333 | 1.000 | +0.000 [+0.000, +0.000] | 4.29 | 2.86 | 0.00 | 255 | 511 | 0 | 0 |
| 2024-07-01 | Original C2 (Experiment B) | 0.382 | 0.859 | +0.049 [+0.030, +0.068] | 3.21 | 1.99 | 0.20 | 219 | 355 | 36 | 156 |

## Pre-registered success rules (judged separately)

- Calibration helps (calibrated Brier below uncalibrated in both periods): **does not pass**
- Primary alert policy useful (lift interval above zero, recall >= 0.25, <= 2 alerts per vegetable per month, in both periods): **does not pass**

Lift intervals describe uncertainty about these test periods only.
