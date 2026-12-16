# How Early Can Retail Customer Inactivity Be Predicted?
## A Leakage-Aware Comparison of Sequential Neural Networks

**Authors:** Edison Hon and Jiachen Tu

This report is the written version of the course project. The [proposal](../proposal/proposal_draft.md)
states the plan; this report states what was run and what was found. Every number comes from
the saved tables under `reports/tables/`.

## 1. Introduction

In non-contractual retail, customers do not cancel. They simply stop buying, so churn has to
be defined as a period without purchases. We treat it as **future purchase inactivity** and
ask two things: whether inactivity can be predicted, and how early a useful warning can be
issued.

We use the public UCI Online Retail II transaction dataset [1]. For a weekly target start
`T`, a customer is labeled inactive when no valid purchase occurs in the fixed 60-day target
window `[T, T+59]`. A warning gap `g ∈ {0, 7, 14, 30}` moves the model's information cutoff
`g` days earlier, to the 90-day observation window `[T-g-90, T-g-1]`. The target window and the
eligible customer-target pairs do not change across gaps, so the experiment measures how
performance changes when the same outcome must be predicted earlier.

The report answers three questions from the proposal.

1. Do neural sequence models improve on logistic regression and XGBoost with RFM and trend
   features?
2. Which architecture is most robust as the warning gap increases?
3. Does attention give a useful temporal interpretation for sparse retail histories?

**Summary of findings.** All four sequence models had higher mean average precision (AP)
than both baselines at every gap. At 30 days, the eight differences ranged from 0.032 to
0.054 AP, with individual, unadjusted 95% bootstrap intervals above zero. At 14 days only
Attention-LSTM versus Logistic Regression had an interval above zero. At 0 and 7 days all
baseline comparisons included zero. Every interval for a sequence model's AP change from
gap zero also included zero. Attention concentrated on the most recent observation bins,
and removing the highest-weighted state changed predicted inactivity probabilities by
6.5 to 7.6 percentage points on average.

## 2. Related Work

RFM summaries are a standard representation of retail behavior, and the Online Retail data
were first studied with RFM-based segmentation [1]. Aggregation is compact, but it can hide
whether purchases are accelerating, declining, or intermittent. Mena et al. [2] showed that
LSTMs applied to sequential RFM variables can outperform regularized logistic regression in
churn prediction. Equihua et al. [3] modeled inter-purchase times with a recurrent survival
framework, emphasizing censoring and the ambiguity of churn in non-contractual settings.
CASPR [4] used Transformer representations of customer activity sequences for downstream tasks
including churn.

These studies motivate sequence learning but do not isolate warning time from outcome
definition. We pair each customer and target date across warning gaps, and compare LSTM [5],
GRU [6], CNN-LSTM, and additive-attention LSTM [7] on identical weekly inputs and chronological
splits.

## 3. Data and Task Definition

### 3.1 Cleaning

We removed transactions without a customer ID and 14,803 cross-sheet duplicate line items,
leaving 809,561 timestamped rows with known customers. Cancelled invoices and transactions
with non-positive quantity or unit price do not count as purchases. They are excluded from
labels but kept as behavioral features: cancellation invoice counts and return values.

### 3.2 Cohort and framing

The rolling index has 80 Monday target dates from 2010-04-05 to 2011-10-10. The primary cohort
requires at least two distinct purchase days in the 30-day-gap observation window, which is the
window available at every gap. It contains 63,891 customer-target pairs for 2,825 customers,
with a 60-day inactivity rate of 32.93%. The same pairs and labels are used at all four gaps.
The 60-day label is positive when

`y(i, T) = 1[ sum of valid purchases by customer i from T to T+59 = 0 ]`.

### 3.3 Inputs

Sequence models receive a `13 × 8` tensor for each sample. The first bin covers six days and
the other twelve cover seven days each, so the bins span the 90-day observation window even
when the customer made no purchase. The eight features are purchase invoices, purchase days,
product-day variety, quantity, revenue, cancellation invoices, return value, and days since
the last purchase (capped at 365). Weeks without purchases are real time steps.

The tabular baselines receive 15 RFM and trend features computed from the same observation
window.

For each gap, sequence preprocessing fits 99.9th-percentile caps for product-day variety,
quantity, revenue, and return value on the training rows. It applies `log1p` to the seven
count and value features and standardizes all eight sequence features using training
statistics. Logistic Regression fits a standardizer on the RFM and trend features.
XGBoost uses those features in their original units.

## 4. Models

| Model | Configuration search | Final choice |
|---|---|---|
| Logistic Regression | L2 strength `C` in {0.01, 0.1, 1, 10} | `C = 0.01` |
| XGBoost | Depth {3, 6}, minimum child weight {5, 1} | Depth 3, minimum child weight 5 |
| LSTM, GRU | Hidden size {64, 128}, learning rate {0.001, 0.0003} | 128, 0.001 |
| CNN-LSTM | Same grid | Hidden size 64, 0.0003 |
| Attention-LSTM | Same grid | Hidden size 64, 0.0003 |

Sequence models share batch size 256, dropout 0.2, AdamW with weight decay 0.0001, and
unweighted binary cross-entropy. Training stops after up to 40 epochs with patience 6 on
validation AP. For each model, one configuration was chosen by mean validation AP across the
four gaps and then locked. Logistic Regression uses balanced class weights. XGBoost and the
sequence models are unweighted.

## 5. Evaluation Protocol

The chronological split purges eight weekly anchors at each boundary to keep adjacent
60-day label windows disjoint. It uses 45 target weeks for training, 10 for validation,
and 9 for testing. The test set has 6,927 customer-target pairs per gap, with 1,677
positives (24.21%). The no-skill AP on the test period is 0.2421.

Hyperparameters and decision thresholds were selected on validation data. Checkpoints and
thresholds were then frozen, with recorded checksums, before the test set was scored once.
XGBoost and the four sequence models use seeds 4776, 4777, and 4778 at every gap.
Logistic Regression has one deterministic fit per gap.

AP is the primary metric for ranking inactive customers under class imbalance. The
positive rate provides the no-skill AP reference for each evaluation cohort. We also report ROC-AUC,
precision, recall, F1, Brier score, and recall within a weekly alert budget of 5% and 10%.

### Uncertainty

The seed standard deviations describe variation across fits. To estimate variation across
test customers with the fits and test weeks held fixed, we use 2,000 bootstrap resamples.
Each draw samples the 1,143 customers with replacement and keeps every target week of
each sampled customer, preserving the dependence between a customer's overlapping labels.
The same draw is applied to all models and gaps. We report 95% percentile intervals and
two-sided bootstrap p-values for 32 sequence-versus-baseline comparisons and 12
within-sequence-model changes from gap zero. These are exploratory, individual contrasts
with unadjusted intervals and p-values.

## 6. Primary Results

### 6.1 Average precision

Mean held-out AP over fitted seeds:

| Model | 0 days | 7 days | 14 days | 30 days |
|---|---:|---:|---:|---:|
| Attention-LSTM | 0.4792 | 0.4824 | 0.4792 | 0.4740 |
| GRU | 0.4749 | 0.4669 | 0.4695 | 0.4656 |
| CNN-LSTM | 0.4695 | 0.4679 | 0.4704 | 0.4661 |
| LSTM | 0.4668 | 0.4712 | 0.4728 | 0.4686 |
| XGBoost | 0.4560 | 0.4574 | 0.4492 | 0.4198 |
| Logistic Regression | 0.4534 | 0.4536 | 0.4427 | 0.4332 |

![Primary test average precision and changes from the 0-day gap](../../reports/figures/primary_test_ap_by_gap.png)

All four sequence models beat both baselines at every gap. Attention-LSTM had the highest
mean AP at all four gaps. The sequence-model advantage grew with the gap: the gap between the
best sequence model and logistic regression rose from 0.026 at 0 days to 0.041 at 30 days,
while XGBoost fell from 0.456 to 0.420. The proposal expected strong XGBoost performance to
indicate that sparse histories are captured by RFM and trend features. XGBoost was instead the
weakest model at the longest gap.

Under a 10% weekly alert budget, XGBoost had the highest recall at 0, 7, and 14 days (0.2391,
0.2389, and 0.2330). Attention-LSTM was close behind at 0.2334, 0.2336, and 0.2304, and slightly
ahead at 30 days (0.2212 against 0.2194).

### 6.2 Statistical uncertainty

The paired customer bootstrap estimates uncertainty in the observed AP differences.

| Contrast | Gaps where the 95% interval excludes zero |
|---|---|
| Attention-LSTM minus Logistic Regression | 14 and 30 days |
| Attention-LSTM minus XGBoost | 30 days |
| GRU, CNN-LSTM, LSTM minus either baseline | 30 days only |
| Each sequence model's AP change from gap zero | None |

- **At 30 days**, all eight intervals are above zero. The lower endpoints range from
  0.0024 to 0.0207 AP, and the unadjusted p-values range from 0.001 to 0.036.
- **At 0 and 7 days**, all eight comparisons at each gap have intervals that include zero.
- **At 14 days**, only Attention-LSTM against Logistic Regression has an interval above zero.
- **Across gaps**, all 12 within-sequence-model intervals include zero. The lowest endpoint
  across those intervals is −0.033 AP, and the highest is +0.027 AP.

Customer-level intervals span a wider range than the reported across-seed standard
deviations of 0.001 to 0.013 AP.

### 6.3 Calibration

Mean predicted inactivity exceeded the observed test rate for all 24 model and gap
combinations, by 8.18 percentage points for CNN-LSTM at gap zero to 18.50 points for logistic
regression at gap 30. This is consistent with prevalence falling from 35.50% in training to
24.21% in test. CNN-LSTM had the lowest calibration error at every gap. The saved
probabilities should not be read as calibrated risks without correction.

![Reliability curves for all six models](../../reports/figures/primary_test_reliability.png)

### 6.4 Temporal attention

We replayed the twelve frozen Attention-LSTM fits on the test set.

![Attention profiles by warning gap and observed outcome](../../reports/figures/attention_weight_profiles.png)

- **Recency dominates.** The final observation bin received the highest mean weight at every
  gap. The four most recent bins received 58.9%, 62.4%, 67.3%, and 73.2% of the weight at gaps
  of 0, 7, 14, and 30 days.
- **The weights matter.** Removing the highest-weighted recurrent state changed the predicted
  probability by 6.54 to 7.55 percentage points on average. Removing the lowest-weighted state
  changed it by 0.030 to 0.046 points.
- **Profiles are similar across outcomes.** Customers who later purchased and customers who
  did not received nearly the same attention profile. Attention shows *where the model looks*,
  not *what distinguishes churners*.

## 7. Robustness Checks

### 7.1 No clipping

We removed the 99.9th-percentile caps and refit the four sequence models (48 fits). Mean
paired AP changes were between −0.00015 and +0.00014 across the 16 model and gap
combinations, and the ranking of all six models was identical at every gap. The conclusions
do not depend on the clipping treatment. Logistic regression and XGBoost do not use the
clipped sequence input, so they were not refit.

### 7.2 Expanded cohort

We repeated the comparison with every customer who had at least one purchase day in the
eligibility window (165,286 pairs, 5,254 customers) and evaluated both on the full expanded
test set and on the original established test customers. All six models were refit with their
locked configurations (64 fits).

Mean AP on the full expanded test set:

| Model | 0 days | 7 days | 14 days | 30 days |
|---|---:|---:|---:|---:|
| Attention-LSTM | 0.6355 | **0.6357** | **0.6365** | **0.6335** |
| GRU | **0.6356** | 0.6354 | 0.6333 | 0.6271 |
| CNN-LSTM | 0.6333 | 0.6330 | 0.6322 | 0.6278 |
| LSTM | 0.6331 | 0.6317 | 0.6323 | 0.6289 |
| XGBoost | 0.6074 | 0.6078 | 0.6068 | 0.6050 |
| Logistic Regression | 0.6043 | 0.6033 | 0.6005 | 0.5972 |

Every model's full-cohort AP is higher on the expanded test set, which has a higher
positive rate (42.22% versus 24.21%). The paired comparison below holds the test samples
and their positive rate fixed. On those established customers, training with the expanded
cohort raised mean AP for all four sequence models at every gap.

| Model | Mean AP change on established customers, across gaps |
|---|---|
| GRU | +0.0103 to +0.0216 |
| CNN-LSTM | +0.0057 to +0.0158 |
| LSTM | +0.0084 to +0.0133 |
| Attention-LSTM | +0.0010 to +0.0070 |
| XGBoost | −0.0331 to −0.0059 |
| Logistic Regression | −0.0107 to −0.0004 |

The paired estimates for both tabular baselines are negative at every gap.

We also repeated the hyperparameter search on the expanded cohort. XGBoost and
Attention-LSTM selected the same configurations as before, and the other four models
selected different ones. The largest absolute test AP change was approximately 0.0035.
Under the newly selected configurations, all four sequence models still scored above
both baselines at every gap. The [verification guide](../../docs/reproduction.md#verify-saved-results)
identifies the original validation screening scores needed to recreate the full tuning table.

### 7.3 Inactivity horizon

We relabeled the outcome as 30, 60, or 90 days without a purchase. A 90-day label needs a
longer purge, so this experiment uses a matched calendar of 41 training, 6 validation, and 4
test weeks, with 3,091 test pairs per gap. Four models were compared at gaps of 0, 14, and
30 days (90 fits).

LSTM and Attention-LSTM took the top two places in all nine horizon and gap combinations.
LSTM led at gap zero under the 30- and 60-day labels; Attention-LSTM led in the other seven.
Under the 90-day label, Attention-LSTM beat logistic regression by 0.049 to 0.067 AP at every
gap. These rankings rest on four held-out weeks, and the top two values differ by less than
0.005 in five of the nine combinations.

## 8. Discussion

**The observed AP advantage is largest at 30 days.** Both baselines had lower mean AP at
30 days than at zero. A possible explanation is that weekly sequence features retain the
timing of purchases when the most recent month of behavior is unavailable.

**Sequence-model AP changes are imprecise.** Every sequence model's mean AP changed by
less than 0.01 between gaps 0 and 30 days. The bootstrap intervals for those differences
all include zero and allow losses of around 0.03 AP. These are results from the offline
evaluation.

**Attention is not an explanation of churn.** The attention weights are informative about
recency and are relied on by the model, but they look the same for customers who churn and
customers who do not.

## 9. Limitations

- **Sample size for model comparison.** The test period covers 9 weeks and 1,143 customers.
  Customer-level intervals are about ±0.03 AP, which is wider than most observed differences
  between sequence models. Attention-LSTM's top rank is based on the mean AP point estimates.
  The bootstrap evaluated sequence models against the baselines and against their own gap-zero AP.
- **Label availability at warning time.** Purging makes adjacent splits' target windows
  disjoint, but at gaps of 14 and 30 days some warning dates precede the date on which the
  previous split's labels became known. A model deployed on those dates could not have used
  those labels for early stopping or thresholds.
- **Calibration under drift.** All models overpredicted inactivity on the test period.
  Thresholds chosen on validation may alert too many customers under a falling inactivity
  rate.
- **Tabular features were not log-transformed.** The baselines received raw RFM and trend
  values, unlike the transformed sequence features. This may disadvantage them.
- **The horizon analysis reuses locked hyperparameters.** The inactivity-horizon
  experiment did not repeat the hyperparameter search. The expanded-cohort analysis did,
  and its conclusions were unchanged.
- **One dataset and one outcome definition.** Results describe a single UK online retailer
  over 23 months.

## 10. Conclusion

In the offline Online Retail II evaluation, the largest observed AP advantages of the
sequence models over the RFM and trend baselines occurred at the 30-day warning gap. At
that gap, all eight unadjusted bootstrap intervals for the baseline comparisons were
above zero. The AP changes across gaps were small in the point estimates and their
intervals allow meaningful losses. In the matched cohort comparison, all four sequence
models improved when trained on the expanded cohort, with the largest gains for GRU.
Attention concentrated on recent behavior, with similar weight profiles for both outcomes.

## Tables

| Table | Contents |
|---|---|
| [Primary AP](../../reports/tables/primary_test_average_precision.csv) | Mean AP, ranks, and paired changes from gap zero |
| [Supporting metrics](../../reports/tables/primary_test_supporting_metrics.csv) | ROC-AUC, Brier score, precision, recall, F1, and budgeted recall |
| [Significance](../../reports/tables/primary_test_significance.csv) | Bootstrap intervals and p-values for AP contrasts |
| [Calibration](../../reports/tables/primary_test_calibration.csv) | Brier score, calibration error, and mean probability minus prevalence |
| [Attention profiles](../../reports/tables/attention_weight_profiles.csv) | Mean attention weight by bin |
| [Readout probe](../../reports/tables/attention_readout_ablation.csv) | Prediction change after removing a state |
| [No clipping](../../reports/tables/no_clipping_test_comparison.csv) | Paired AP and Brier changes |
| [Expanded cohort, six models](../../reports/tables/expanded_cohort_test_comparison_six_models.csv) | AP on all customers and on matched established customers |
| [Expanded cohort hyperparameter search](../../reports/tables/expanded_cohort_hyperparameter_search.csv) | Locked and searched configurations on the expanded cohort |
| [Inactivity horizons](../../reports/tables/label_horizon_test_comparison.csv) | AP by horizon and gap |

## References

[1] D. Chen. *Online Retail II*. UCI Machine Learning Repository, 2012. doi:10.24432/C5CG6D.

[2] C. G. Mena, A. De Caigny, K. Coussement, K. W. De Bock, and S. Lessmann. Churn prediction
with sequential data and deep neural networks: A comparative analysis. 2019. arXiv:1909.11114.

[3] J. P. Equihua, H. Nordmark, M. Ali, and B. Lausen. Modelling customer churn for the retail
industry in a deep learning based sequential framework. arXiv:2304.00575, 2023.

[4] P.-J. Chen, S. Bhatnagar, S. Goyal, D. K. Kowalczyk, and M. Shrivastava. CASPR: Customer
activity sequence-based prediction and representation. arXiv:2211.09174, 2022.

[5] S. Hochreiter and J. Schmidhuber. Long short-term memory. *Neural Computation*, 9(8):1735–1780,
1997.

[6] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, and
Y. Bengio. Learning phrase representations using RNN encoder-decoder for statistical machine
translation. arXiv:1406.1078, 2014.

[7] D. Bahdanau, K. Cho, and Y. Bengio. Neural machine translation by jointly learning to
align and translate. In *International Conference on Learning Representations*, 2015.
