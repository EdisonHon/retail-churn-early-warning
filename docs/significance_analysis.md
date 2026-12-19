# Significance of the Primary AP Contrasts

The analysis uses the saved [primary test predictions](primary_experiment.md#held-out-test-and-reporting)
for six models, four warning gaps, and 64 physical fits. Each gap has 6,927 matched test
samples for 1,143 customers. The seed standard deviations in the primary tables describe
variation across fits. The customer bootstrap estimates how AP contrasts vary with the sampled
test customers, conditional on the fitted models and the observed test weeks.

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
percentile interval, and a two-sided bootstrap p-value. The p-value is twice the smaller
tail share, with one added to both the count and the sample size. We report unadjusted
intervals and p-values for individual contrasts as an exploratory analysis across 44 comparisons.

## Reproduction

To reproduce Tables C1 and C2 from saved results, follow the
[extended Release instructions](reproduction.md#extended-release).
For a new [primary experiment](primary_experiment.md), run the command below after test evaluation.
The script audits all 72 frozen result slots and 64 prediction files against the primary
protocol, validation lock, test sample metadata, and saved metrics before resampling.

```powershell
python scripts/significance_tests.py --table outputs/reproduced_reports/tables/primary_test_significance.csv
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

At 0 and 7 days, all 16 intervals include zero. The observed differences range from
0.0095 AP (GRU versus XGBoost at 7 days) to 0.0288 AP (Attention-LSTM versus Logistic
Regression at 7 days), with p-values from 0.0740 to 0.5007.
At 14 days, the interval for Attention-LSTM
against Logistic Regression excludes zero, with a difference of 0.0366 and a p-value of
0.0260. The interval for Attention-LSTM against XGBoost at 14 days has a lower bound of
-0.0004.

All 12 sequence-model AP changes from gap zero have intervals that include zero. The
observed changes range from -0.0092 to 0.0060. Across these contrasts, the lowest interval
endpoint is -0.033 and the highest is 0.027. The results are consistent with losses of
about 0.03 AP for some sequence models at earlier gaps.

The [primary AP table](../reports/tables/primary_test_average_precision.csv) reports seed
standard deviations from 0.0004 to 0.0134 across the stochastic models. The bootstrap
intervals instead capture variation across customers for each contrast. Bootstrap comparisons
cover the two baselines and each sequence model's
own changes across gaps. The relative ranks of the four sequence models are point estimates.
