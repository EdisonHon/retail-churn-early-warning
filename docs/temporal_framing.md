# Temporal Framing

Analysis date: 2026-11-09

## Prediction question

For every weekly target start \(T\), the model predicts whether a customer will make no
valid purchase during the fixed 60-day target window \([T, T+59]\).

For a warning gap \(g\), the warning date is \(T-g\). The activity features use the
90 days ending on the preceding day:

\[
\text{observation}(T,g)=[T-g-90,\;T-g-1].
\]

Thus, changing the warning gap moves the information cutoff earlier but does **not** move the
future event being predicted. For example:

| Warning gap | Observation window | Target window |
|---:|---|---|
| 0 days | \(T-90\) through \(T-1\) | \(T\) through \(T+59\) |
| 7 days | \(T-97\) through \(T-8\) | \(T\) through \(T+59\) |
| 14 days | \(T-104\) through \(T-15\) | \(T\) through \(T+59\) |
| 30 days | \(T-120\) through \(T-31\) | \(T\) through \(T+59\) |

This makes the gap experiment a direct test of how early the same inactivity outcome can be
predicted.

## Cohort rule

To compare warning gaps fairly, eligibility is determined once using the earliest available
90-day window, which is the 30-day-gap observation window. The same customer-target pairs are
then retained for all four gaps.

- **Primary (established) cohort:** at least two distinct purchase days in that eligibility
  window.
- **Robustness (all-active) cohort:** at least one purchase day in that eligibility window.

This rule prevents the sample population from changing when the warning gap changes. A customer
can have zero purchases in the more recent zero-gap window even though they were eligible from
the earlier common window; that is expected and is useful early-warning information.

## Resulting sample

The rolling index contains 80 Monday target dates from 2010-04-05 through 2011-10-10.
It contains 661,144 rows after expanding each customer-target pair across four warning gaps.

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

An invoice-event representation can remain a secondary ablation, with explicit time-gap features
and padding masks. It should not be the primary comparison because its median sequence is too
short for a meaningful local convolution in CNN-LSTM.

## Evaluation implications

- Use chronological, not random, splits. Weekly label rates in the primary cohort range from
  22.06% to 51.48%, with the highest rates around the 2010 holiday/New Year period.
- Purge overlapping 60-day label windows at split boundaries.
- Fit preprocessing, class weights, and decision thresholds using training/validation data only.
- Use average precision as the primary ranking metric, with ROC-AUC, F1, recall, precision,
  and calibration as supporting metrics. Compare models on matched customer-target pairs.
- Treat all-active customers and 30-/90-day inactivity horizons as robustness analyses, not as
  replacements for the primary design.

