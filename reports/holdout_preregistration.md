# Final holdout test: pre-registration

**Status: APPROVED on 17 December 2026**, with four clarifications from review included below (data-quality gate, frozen models, bootstrap unit, small-sample wording). This file is committed **before** any price data after 10 March 2026 is downloaded or parsed. The Git commit date is the record that the plan came first. Nothing here changes after the holdout data has been seen; any unavoidable deviation is recorded in a separate section, with the reason, before results are interpreted.

## 1. Holdout data
- **Source:** Central Bank of Sri Lanka daily price reports, Dambulla **wholesale** prices for the 9 core vegetables (Beans, Big Onion (Imp), Brinjal, Cabbage, Carrot, Potato (Local), Pumpkin, Snake gourd, Tomato).
- **Period:** 11 March 2026 to the last report available on the day of collection.
- **Same preprocessing as all experiments:** zero prices treated as missing, weekly means (weeks ending Sunday), forward-fill of at most 3 weeks, labels and scores only where the needed weeks have recorded prices.
- **Gate check before any holdout row is used:** the same parser is run on reports from 1 Dec 2025 to 10 Mar 2026 and compared with the existing dataset, with two separate conditions that must both hold:
  - **Coverage:** at least 95% of the expected overlapping (date, vegetable) records that have a price in the existing dataset are found by the parser.
  - **Accuracy:** at least 95% of the matched records agree within Rs 1.

  If either fails, the parser is fixed using that overlap period only, and the check is repeated. The item-name mapping between the reports and the dataset is written into the parser before the check. Coverage and accuracy figures are reported in the results.

## 2. Models (fixed; no retuning, no new features, no weather)
- Trained once on **all** eligible rows whose target dates are on or before 8 March 2026. Holdout forecast origins start at 15 March 2026, so no training target falls in the holdout.
- **Frozen:** model parameters, feature definitions, preprocessing and random seeds. The models are not retrained, tuned or recalibrated with any holdout observation.
- **Rolling forecasts:** for each holdout week, the frozen models are applied to that week's features. The only thing that updates is the input: the already defined price-history features (recent lags, changes, volatility) are recomputed from prices recorded up to that forecast date, as they would be in real use.
- **C2** spike model and **M2** price model: gradient boosting with exactly the price-history features, hyperparameters and seed used in the experiments; C2 is not calibrated.
- **Baselines:** C0 (training spike rate), C1 (logistic regression, 3 price signals), naive "price stays the same".

## 3. Hypotheses and success criteria
Each is judged on its own; all results are reported whatever they show.

| # | Hypothesis | Passes if |
|---|---|---|
| H1 (primary) | The **weekly top-2 ranking** (each forecast week, the 2 of 9 vegetables with the highest C2 spike risk; ties alphabetical) warns better than random | 95% block-bootstrap interval of lift (precision minus holdout spike rate) above zero, **and** recall at least 0.25 |
| H2 | C2 ranks spike risk better than no skill | 95% interval of PR-AUC(C2) minus PR-AUC(C0) above zero |
| H3 | At 4 weeks ahead, M2 forecasts prices better than naive | M2 has lower MAPE **and** lower MAE than naive |

Also reported, without a pass/fail claim: C1 PR-AUC; M2 vs naive at 2 weeks; per-vegetable results; alerts, false alarms and missed spikes per vegetable per month for the top-2 rule.

**Uncertainty:** moving-block bootstrap with **4-week time blocks** as the resampling unit (2,000 resamples, seed 0). Each sampled block keeps all 9 vegetables of those weeks together, preserving the dependence between vegetables in the same week. The same resampled blocks are used for every model and rule being compared, and for H1 the lift (ranking precision minus the spike rate of the same resample, i.e. the expected precision of random alerting) is computed within each resample.

**Too little data:** about 35 to 40 forecast weeks are expected. If fewer than 20 weeks with recorded labels are available for a hypothesis, it is reported as **inconclusive** rather than pass or fail. Twenty weeks give only about five 4-week blocks, and 35 to 40 weeks only nine or ten, so **every holdout result is described as preliminary**, including an interval that excludes zero. A fail may mean too little data rather than no effect, and the report will say so.

**Independence of results:** H1, H2 and H3 are reported separately. A pass on one is never used to soften or hide a fail on another.

## 4. Procedure
1. Approve and commit this file.
2. Write the evaluation script and its tests, and run them on the **development** data only (as a dry run) to confirm it works.
3. Write the Central Bank report parser and pass the gate check in section 1.
4. Collect the holdout data and commit it.
5. Run the evaluation **once**, on the author's machine, and commit `reports/holdout_results.md` whatever it shows.
