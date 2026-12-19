# Guide to the report and results

[Project overview](../README.md) · [Final report (PDF)](../reports/final/final_report.pdf) · [Proposal (PDF)](../reports/proposal/proposal.pdf) · [Reproduction guide](reproduction.md)

The tables and figures below are in Git. You can check the numbers in the report directly
in a browser. To recalculate them from saved predictions, use the
[Release instructions](reproduction.md#verify-saved-results).

## From a question to a result

| Question | Final report | Evidence in the repository | Method |
|---|---|---|---|
| What changes when the warning moves earlier? | Figure 1, p. 2 | [Window definitions](temporal_framing.md) and [split dates](model_input_audit.md#purged-chronological-split) | [Sample construction](../src/retail_churn/features/framing.py) |
| Which configurations won on validation? | Tables A1–A2, p. 9 | [Candidate grid](../configs/primary_experiment.yaml) and [selected settings and validation AP](../configs/primary_selected.yaml) | [Model selection](primary_experiment.md#screening-and-the-first-lock) |
| Which models ranked inactive customers highest? | Table 1 and Figure 2, p. 4 | [Mean AP, ranks and paired changes](../reports/tables/primary_test_average_precision.csv) · [AP plot](../reports/figures/primary_test_ap_by_gap.png) | [Test protocol](primary_experiment.md#held-out-test-and-reporting) |
| How uncertain are those comparisons? | Tables C1–C2, p. 11 | [44 paired contrasts](../reports/tables/primary_test_significance.csv) | [Customer bootstrap](significance_analysis.md) |
| Who would be contacted under a fixed weekly budget? | Tables 2 and B1, pp. 5 and 10 | [Recall at 5% and 10%, threshold metrics, ROC-AUC and Brier score](../reports/tables/primary_test_supporting_metrics.csv) | [Metric definitions](primary_experiment.md#primary-result-tables-and-figure) |
| Do the probabilities match observed inactivity? | Tables 2 and B1, Figure B1, pp. 5 and 10 | [Calibration metrics](../reports/tables/primary_test_calibration.csv) · [Bin counts and rates](../reports/tables/primary_test_calibration_bins.csv) · [Reliability curves](../reports/figures/primary_test_reliability.png) | [Calibration](calibration_analysis.md) |
| Which parts of the history receive the most weight? | Section 7 and Figure 3, p. 6 | [Attention profiles](../reports/figures/attention_weight_profiles.png) · [Weights by bin](../reports/tables/attention_weight_profiles.csv) · [State removal](../reports/tables/attention_readout_ablation.csv) | [Temporal attention](attention_analysis.md) |

### Check one result by hand

For Table 1, find `model = attention_lstm` and `warning_gap_days = 30` in the
[AP table](../reports/tables/primary_test_average_precision.csv). The `mean_ap` value
`0.47402165` rounds to **0.4740**. Two comparisons use this same score.

- **Table C1** compares against Logistic Regression at 30 days. The difference is
  `0.47402165 − 0.43321460 ≈ +0.0408` AP.
- **Table C2** compares against Attention-LSTM at gap zero. The difference is
  `0.47402165 − 0.47918890 ≈ −0.0052` AP. The abstract describes the benefit of waiting
  until the target period begins, which reverses the sign.

In the [bootstrap table](../reports/tables/primary_test_significance.csv), filter to the same
model and gap, then choose `reference = logistic_regression` or `reference = gap_0`.
The intervals describe uncertainty across customers. The AP table's `seed_sd` describes
variation across fits.

### Reading the supporting analyses

- **Calibration.** Every model overestimated inactivity on average at every gap.
  CNN-LSTM had the lowest mean calibration error with the ten fixed bins.
- **Attention.** The four most recent available bins received 58.9% to 73.2% of the
  mean weight across gaps. Each LSTM state can also carry information from earlier bins.

## Robustness checks

Table 3 on page 5 summarizes the checks. Appendix D on page 12 gives the individual results.
Read the test population before comparing scores. AP depends on how common inactivity is.

| Report table | What changed? | Test population and result column | Data and method |
|---|---|---|---|
| D1 | Removed the upper caps on four weekly features | 6,927 primary pairs, `mean_paired_ap_change` | [CSV](../reports/tables/no_clipping_test_comparison.csv) · [No clipping](no_clipping_sensitivity.md) |
| D2 | Required one purchase day instead of two for training and validation | The same 6,927 primary pairs, `mean_paired_ap_change_on_matched` | [Six-model CSV](../reports/tables/expanded_cohort_test_comparison_six_models.csv) · [Expanded cohort](expanded_cohort_sensitivity.md#six-model-extension) |
| D3 | Repeated the configuration search on the larger cohort | 17,694 expanded pairs, `test_ap_change` | [CSV](../reports/tables/expanded_cohort_hyperparameter_search.csv) · [Retuning](hyperparameter_search.md) |
| D4 | Predicted 30, 60 or 90 days of inactivity at gaps of 0, 14 and 30 days | 3,091 pairs on a shared four-week test calendar, `mean_ap` | [CSV](../reports/tables/label_horizon_test_comparison.csv) · [Matched horizons](label_horizon_sensitivity.md) |

The [original four-model comparison](../reports/tables/expanded_cohort_test_comparison.csv)
is a separate run. Table D2 uses the six-model extension. Table D3 uses a second six-model
run as its reference. For D4 we refit the 60-day models on the shorter calendar, so those
scores differ from Table 1. LSTM and Attention-LSTM held the top two ranks among the
four models in all nine horizon and gap combinations.

## Data and background

- [Raw workbook audit](raw_workbook_audit.md) covers the original UCI sheets.
  [Model input audit](model_input_audit.md) covers the cleaned rows, features and split boundaries.
- [Literature map](literature_review.md) explains how the project relates to the papers in
  the proposal. The [BibTeX file](../reports/references.bib) lists the project references.
- [Primary experiment](primary_experiment.md) covers screening, frozen thresholds and the
  held-out evaluation. The [reproduction guide](reproduction.md) lists the commands in order.
