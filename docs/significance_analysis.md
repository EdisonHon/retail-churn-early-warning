# Significance of the Primary AP Contrasts

The analysis uses the saved [primary test predictions](primary_experiment.md#held-out-test-and-reporting)
for six models, four warning gaps, and 64 physical fits. Each gap has 6,927 matched test
samples for 1,143 customers. The seed standard deviations in the primary tables describe
variation from random initialization only. This analysis describes sampling variation in the
test customers.

## Method

The analysis is a paired bootstrap over customers. Each of 2,000 resamples draws the 1,143
test customers with replacement and keeps every target week of each drawn customer. This
keeps the correlation between a customer's overlapping 60-day labels inside the resample.

The same customer draw is applied to every model and warning gap, so each contrast compares
models on the same resampled customers. Average precision is computed with integer row
weights, which equals scoring a dataset with duplicated rows. Each model's AP is averaged
over its fitted seeds. Logistic Regression has one fit.

For each sequence model, the analysis reports two kinds of contrast.

- **Baseline difference.** The model's mean AP minus the Logistic Regression or XGBoost mean
  AP at the same gap.
- **Gap change.** The model's mean AP at gaps of 7, 14, and 30 days minus its mean AP at gap
  zero.

Each contrast has the observed value on the original test set, the mean over resamples, a 95%
percentile interval, and a two-sided p-value. The p-value is twice the smaller tail share,
with one added to the count and the sample size so that it stays above zero.

## Reproduction

Use the completed [primary experiment](primary_experiment.md) from the repository root.
The script audits all 72 frozen result slots and 64 prediction files against the primary
protocol, validation lock, test sample metadata, and saved metrics before resampling.

```powershell
python scripts/significance_tests.py
```

The [significance table](../reports/tables/primary_test_significance.csv) contains 44 rows:
32 baseline differences and 12 gap changes. Use `--resamples` and `--seed` to change the
resample count, which defaults to 2,000, and the seed, which defaults to 4776. The same seed
reproduces the table exactly. For a separate run, pass its `test` subdirectory with
`--test-dir`. Use `--protocol` and `--lock` to point to custom protocol and lock files.

## Findings

The observed values match the differences and changes in the
[primary AP table](../reports/tables/primary_test_average_precision.csv).

| Warning gap | Sequence models with a 95% interval above zero | Narrowest baseline interval |
|---|---|---:|
| 0 days | None of the 8 baseline differences | 0.057 |
| 7 days | None of the 8 baseline differences | 0.051 |
| 14 days | Attention-LSTM against Logistic Regression | 0.057 |
| 30 days | All 8 baseline differences | 0.059 |

At 30 days, every sequence model scored higher AP than both baselines. The observed
differences range from 0.0324 to 0.0543, the interval lower bounds range from 0.0024 to
0.0207, and the p-values range from 0.0010 to 0.0360.

At 0 and 7 days, the observed advantages of 0.0109 to 0.0288 have intervals that include
zero, with p-values from 0.0740 to 0.5007. At 14 days, the interval for Attention-LSTM
against Logistic Regression excludes zero, with a difference of 0.0366 and a p-value of
0.0260. The interval for Attention-LSTM against XGBoost at 14 days has a lower bound of
-0.0004.

No gap change is distinguishable from zero. The observed changes range from -0.0092 to
0.0059, and their intervals range from about -0.033 to 0.027, with p-values from 0.0960 to
0.9875. The analysis therefore finds no detectable loss from warning up to 30 days earlier. It
also cannot exclude a loss of about 0.03 AP for an individual sequence model.

The customer-level intervals are wider than the seed standard deviations of 0.001 to 0.013 in
the primary table. Sampling variation in the test customers, rather than random
initialization, limits the precision of the model comparison. The analysis covers contrasts
with the two baselines and changes across gaps. It does not test differences among the four
sequence models, whose mean AP values differ by less than 0.013 within each gap.
