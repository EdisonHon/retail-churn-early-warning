# Model Input and Split Audit

Audit date: 2026-11-09

The counts and feature statistics below describe the cleaned inputs after deduplication
across workbook sheets. The preparation step removed 14,803 cross-sheet copies from
timestamped rows with known customers, leaving 809,561 rows. The corresponding audit files
are `outputs/metrics/transaction_quality.json` and `outputs/metrics/dataset_audit.json`.
Generate them by following the [data preparation workflow](reproduction.md#prepare-the-data).
See the [raw workbook audit](raw_workbook_audit.md) for statistics before deduplication.

## Scope

This audit covers the primary model inputs for established customers, a 90-day observation
window, a fixed 60-day inactivity target, and warning gaps of 0, 7, 14, and 30 days.
See the [primary experiment protocol](primary_experiment.md) for the subsequent model fits.

## Tabular input and alignment

The [feature builder](../src/retail_churn/features/rfm_trend.py) computes 15 predictors for
Logistic Regression and XGBoost. Each row represents one customer, target date and gap.

| Group | Features |
|---|---|
| Recency, frequency and monetary value | Days since the last purchase, invoice count, purchase revenue |
| Activity | Purchase days, active time bins, product-day variety |
| Order size | Average order value and average quantity per order |
| Cancellations and returns | Cancelled share of invoices and return value divided by purchase revenue |
| Change over time | Changes in invoice count and revenue over the latest 30 days versus the preceding 30, plus the two weekly slopes |
| History | Days since the customer's first observed purchase at the cutoff |

Recency and tenure can use purchases before the 90-day window. Both respect the observation
cutoff. The [loader](../src/retail_churn/data/model_inputs.py) selects one active split and
one gap, joins the table by `SampleID` and uses those IDs as row indices in the weekly array.
Customer IDs, dates, split, gap, sample IDs and labels stay outside the predictors.

## Neural input

Each sample is stored as an unscaled `13 x 8` array. The first relative-time bin contains the
earliest six days of the observation window; the following twelve bins contain seven days each.

| Feature | Definition |
|---|---|
| `purchase_invoice_count` | Distinct valid purchase invoices in the bin |
| `purchase_day_count` | Days containing at least one valid purchase |
| `product_day_variety` | Sum of distinct customer-product combinations by purchase day |
| `purchase_quantity` | Valid purchased units |
| `purchase_revenue` | Valid purchase value |
| `cancellation_invoice_count` | Distinct cancelled invoices |
| `return_value` | Absolute value of cancelled or negative-quantity rows |
| `days_since_last_purchase` | Recency at the end of the bin, capped at 365 days |

The raw `255,564 × 13 × 8` array occupies approximately 101.4 MiB. The two transformed arrays
use the same row order and shape. Weeks without purchases are real time steps. Their purchase
features are zero before transformation, while recency and return features can still carry
information.

## Purged chronological split

There are 80 weekly target anchors. A 60-day label requires eight unused weekly anchors at each
boundary so that the earlier split's target window ends before the next split begins. Of the 80
anchors, 64 are retained for modeling and 16 are assigned to purge intervals.

| Partition | Target dates | Anchors | Customer-target pairs per gap | Rows across four gaps | Customers | Inactivity rate |
|---|---|---:|---:|---:|---:|---:|
| Train | 2010-04-05 to 2011-02-07 | 45 | 38,104 | 152,416 | 2,292 | 35.50% |
| Purge 1 | 2011-02-14 to 2011-04-04 | 8 | 6,606 | 26,424 | 1,213 | 37.27% |
| Validation | 2011-04-11 to 2011-06-13 | 10 | 6,135 | 24,540 | 967 | 25.48% |
| Purge 2 | 2011-06-20 to 2011-08-08 | 8 | 6,119 | 24,476 | 1,071 | 29.58% |
| Test | 2011-08-15 to 2011-10-10 | 9 | 6,927 | 27,708 | 1,143 | 24.21% |

The final training target ends on 2011-04-07 and validation begins on 2011-04-11. The final
validation target ends on 2011-08-11 and testing begins on 2011-08-15. Neither boundary
has overlapping label windows.

**Label availability at the warning date is a separate question.** The last validation
label becomes available on August 12. The 30-day warning for the first test target
would have been issued on July 16. A threshold chosen on the full validation split
could only be fixed after that warning.

| Gap | Validation warnings before all training labels mature | Test warnings before all validation labels mature |
|---:|---:|---:|
| 0 days | 0 of 10 | 0 of 9 |
| 7 days | 1 of 10 | 1 of 9 |
| 14 days | 2 of 10 | 2 of 9 |
| 30 days | 4 of 10 | 4 of 9 |

These counts follow the [loader's label availability check](../src/retail_churn/data/model_inputs.py).
The offline comparison keeps the same target weeks for all models. To replay a historical
warning, training and threshold selection would have to use only labels available on that date.

The retained-anchor proportions are 70.31% train, 15.63% validation, and 14.06% test, which is
the closest whole-anchor allocation to 70/15/15 after purging.

## Leakage and integrity checks

Run `python scripts/check_model_inputs.py` to check the saved input alignment and report
warning dates at the current split boundaries.

The dataset audit verified the following properties:

- 255,564 unique sample IDs align exactly with the feature-array rows.
- Every raw sequence contains 13 time steps and finite, non-negative feature values.
- Every observation window contains exactly 90 days.
- Every target window contains exactly 60 days.
- The realized observation-to-target gap is exactly 0, 7, 14, or 30 days as assigned.
- Labels and split assignments are invariant across gaps for a customer-target pair.
- Transactions in the warning gap or target window are excluded from features.
- Training/validation and validation/test target windows do not overlap.

Some customers occur in more than one chronological split: 744 occur in both train and
validation, 767 in both train and test, and 640 in both validation and test. This is intentional:
the task evaluates later behavior of an established customer population, not cold-start
generalization to unseen customer IDs. `CustomerID` is metadata only and is never a model input.

## Sparsity and distribution shift

Across retained splits, 78.31% of raw purchase invoice count cells are zero. Only 1.03% of full
sequences contain no purchase at all, because the established-customer eligibility window
ensures historical activity. At gap 0, the all-zero purchase-sequence rates are 2.33% in train,
1.87% in validation, and 2.12% in test; at gap 30 they are zero by construction.

The class rate declines from 35.50% in train to 25.48% in validation and 24.21% in test. This is
expected seasonality and temporal distribution shift, so it should not be removed by reshuffling
the data. For context, the no-skill average-precision baseline on the test period is 0.2421.

## Outliers and preprocessing decision

| Feature per time bin | 90th percentile | 99th percentile | 99.9th percentile | Maximum |
|---|---:|---:|---:|---:|
| Purchase invoices | 1 | 2 | 6 | 39 |
| Product-day variety | 18 | 71 | 150 | 456 |
| Purchase quantity | 193 | 1,144 | 6,362 | 93,230 |
| Purchase revenue | 353.35 | 1,793.60 | 9,715.37 | 71,601.44 |
| Return value | 0 | 60.75 | 780.52 | 15,072.75 |

The main array uses the following preprocessing steps for each gap.

1. Fit 99.9th-percentile upper limits for product-day variety, purchase quantity, purchase
   revenue, and return value using training rows.
2. Apply `log1p` to the seven count and value features.
3. Fit standardization for all eight features on the transformed training rows.
4. Apply the frozen parameters to every row for the gap so that the saved arrays stay aligned.

The no-clipping array keeps `log1p` and fits its own standardization on unclipped training rows.
Both sets of parameters are stored in `data/processed/weekly_preprocessing_parameters.json`.
Purge rows remain in the saved artifacts for alignment and are excluded from training and
evaluation.
