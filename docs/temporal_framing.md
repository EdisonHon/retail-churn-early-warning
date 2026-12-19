# Temporal Framing

Analysis date: 2026-11-09

## Prediction question

For each Monday `T`, the label is 1 if a customer makes no valid purchase during
`[T, T + 59]`. We score the customer on `T − g` using 90 days of activity ending the
day before that warning. All date ranges are inclusive.

For example, the first test target starts on August 15, 2011. Every row below asks about
purchases from August 15 through October 13, 2011. The last column shows the latest
transaction date available to the model.

| Gap | Observation window | Warning date | Latest transaction date |
|---:|---|---|---|
| 0 days | `T − 90` through `T − 1` | Aug 15 | Aug 14 |
| 7 days | `T − 97` through `T − 8` | Aug 8 | Aug 7 |
| 14 days | `T − 104` through `T − 15` | Aug 1 | Jul 31 |
| 30 days | `T − 120` through `T − 31` | Jul 16 | Jul 15 |

[Figure 1 in the report](../reports/final/final_report.pdf) illustrates the two endpoint
gaps. The [index builder](../src/retail_churn/features/framing.py) applies these rules
to every eligible customer and target date.

## Cohort rule

To compare warning gaps fairly, eligibility is determined once using the earliest available
90-day window, which is the 30-day-gap observation window. The same customer-target pairs are
then retained for all four gaps.

- **Primary (established) cohort:** at least two distinct purchase days in that eligibility
  window.
- **Robustness (all-active) cohort:** at least one purchase day in that eligibility window.

This rule prevents the sample population from changing when the warning gap changes. A customer
can meet the eligibility rule and then make no purchases in the more recent zero-gap window.
That history is informative and remains in the dataset.

## Resulting sample

The rolling index contains 80 Monday target dates from 2010-04-05 through 2011-10-10.
It contains 661,144 rows after expanding each customer-target pair across four warning gaps.
The counts include both purge intervals. The established cohort is a subset of the
all-active cohort.

| Cohort | Customer-target pairs per gap | Unique customers | 60-day inactivity rate |
|---|---:|---:|---:|
| Primary: established | 63,891 | 2,825 | 32.93% |
| Robustness: all active | 165,286 | 5,254 | 52.73% |

The label-invariance check passed: every customer-target pair has exactly the same label at
0-, 7-, 14-, and 30-day warning gaps.

## Sequence sparsity

The primary cohort remains sparse even after requiring two eligibility purchase days.

| Gap | Median invoices in observation | 90th percentile invoices | Median active weeks (of 13) | Zero-invoice observations |
|---:|---:|---:|---:|---:|
| 0 days | 2 | 6 | 2 | 2.93% |
| 7 days | 2 | 6 | 2 | 1.68% |
| 14 days | 3 | 6 | 2 | 0.79% |
| 30 days | 3 | 6 | 2 | 0.00% |

For all-active customers, the median is only one invoice and one active week. The apparent
improvement at longer gaps is a consequence of the common eligibility window: the 30-day-gap
observation window is exactly the window used to establish eligibility.

## Weekly sequence representation

The primary sequence input has 13 relative-time bins, with the earliest bin covering six days
and the other twelve covering seven days each. LSTM, GRU, CNN-LSTM, and Attention-LSTM share
this input. Each bin represents elapsed time even when the customer makes no purchases.

The [model input audit](model_input_audit.md#neural-input) lists the eight stored features and
the training-only preprocessing. Recency may use an earlier purchase, provided it occurred
on or before the end of the bin.

The median history contains only two or three invoices. Weekly bins give the convolution
and recurrent layers a consistent time scale and preserve periods without transactions.

## Evaluation implications

We [split the data chronologically](model_input_audit.md#purged-chronological-split)
and purge eight target weeks at each boundary. The target windows are disjoint across
splits, but some early warnings fall before all earlier labels have matured. The results
measure ranking performance in an offline comparison.

The [primary experiment](primary_experiment.md) uses a fixed 60-day outcome and four
warning gaps. The [expanded cohort](expanded_cohort_sensitivity.md) changes eligibility.
The [matched-horizon comparison](label_horizon_sensitivity.md) changes the length of
the outcome period and evaluates four models at gaps of 0, 14 and 30 days.
