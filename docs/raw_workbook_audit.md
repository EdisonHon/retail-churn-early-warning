# Online Retail II: Initial Data Audit

Audit date: 2026-11-07

This is an audit of the raw workbook before cross-sheet deduplication. Run
`python scripts/audit_raw_workbook.py` to reproduce the workbook audit. For the cleaned
transactions and the final model input counts, see the [model input audit](model_input_audit.md).

## Source integrity

- Source: UCI Machine Learning Repository, Online Retail II
- License: CC BY 4.0
- Archive SHA-256: `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`
- Workbook SHA-256: `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`

## Coverage and quality

| Measure | Value |
|---|---:|
| Raw line-item rows | 1,067,371 |
| 2009-2010 sheet rows | 525,461 |
| 2010-2011 sheet rows | 541,910 |
| Rows missing customer ID | 243,007 (22.77%) |
| Cancelled-invoice rows | 19,494 |
| Non-positive-quantity rows | 22,950 |
| Non-positive-price rows | 6,207 |
| Valid positive purchase rows | 805,549 |
| Valid customers | 5,878 |
| Valid invoices | 36,969 |
| Valid date range | 2009-12-01 to 2011-12-09 |

For label construction, a valid purchase requires a known customer ID, a non-cancelled
invoice, positive quantity, positive price, and a valid timestamp. Cancellations and returns contribute
to the historical inputs. They do not count as purchases in the inactivity label.

## Customer sparsity

| Distribution | 25th percentile | Median | 75th percentile | 90th percentile |
|---|---:|---:|---:|---:|
| Valid invoices per customer | 1 | 3 | 7 | 13 |
| Purchase days per customer | 1 | 3 | 6 | 12 |
| Active span in days | 0 | 221 | 512 | 667 |

- 1,623 customers (27.61%) have only one valid invoice.
- 1,689 customers (28.73%) have purchases on only one day.

This makes the cohort definition a substantive modeling decision. Including every observed
customer turns much of the task into first-to-second-purchase prediction. We compare [established and all-active customers](expanded_cohort_sensitivity.md)
using the same eligibility window.

## Inactivity labels

The initial five-snapshot calculation was used only to select a plausible 60-day target horizon.
It has now been superseded by the paired rolling-window analysis in
[`temporal_framing.md`](temporal_framing.md). In the final definition, the target window is fixed
while only the observation cutoff changes with the warning gap. Consequently, the label rate is
identical across gaps for the same customer-target sample.

## From workbook rows to model inputs

The counts above describe the workbook as received. Of 824,364 timestamped rows with a
known customer, 14,803 were extra copies across the two sheets. Removing those copies
left 809,561 rows, including 791,045 valid purchase rows. The preparation step kept
repeated rows within a single sheet. See [transaction preparation](../src/retail_churn/data/prepare.py)
and the [model input audit](model_input_audit.md) for the cleaned data used in the experiments.
