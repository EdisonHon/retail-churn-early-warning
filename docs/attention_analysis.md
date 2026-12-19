# Temporal Attention Analysis

The analysis uses the twelve frozen Attention-LSTM fits from the
[primary experiment](primary_experiment.md): four warning gaps and seeds 4776, 4777, and 4778.
Each fit replays the same 6,927 held-out customer-target pairs for its gap. The replay checks
the exact saved sample order, the original test probabilities, and the 13 normalized weights
per sample. The model scores recurrent states spanning the 90 days before the warning date.
Bin 1 spans the earliest six days, and bins 2 through 13 span seven days each.

## Attention profiles

For each fit, the profile averages the weights across test samples, with separate profiles
for customers who purchased during the target window and those who did not. The figure
shows the mean and one sample standard deviation across the three fitted seeds. The
[weight table](../reports/tables/attention_weight_profiles.csv) also includes the full-cohort
profile and the date offsets of each bin relative to the warning date.

![Attention profiles by warning gap and observed outcome](../reports/figures/attention_weight_profiles.png)

The final observation bin received the highest mean weight at every gap, including in
both outcome groups. The four most recent available bins together received 58.9%, 62.4%,
67.3%, and 73.2% of the full-cohort weight for gaps of 0, 7, 14, and 30 days, respectively.
The bins are relative to each warning date. For example, the latest bin at a 30-day gap
covers days `T - 37` through `T - 31` relative to target start `T`.

## Readout sensitivity

For each test sample, the probe removes either the highest-scored or lowest-scored
recurrent state from the attention pool. It holds the encoder states fixed and
renormalizes the remaining scores with the original softmax. Tied scores select the
earliest bin for the highest-score removal and the latest bin for the lowest-score
removal. The [readout table](../reports/tables/attention_readout_ablation.csv) reports
mean absolute changes to logits and probabilities, and the seed SD of the paired logit
change difference.

Across gaps, removing the highest-scored state changed the predicted probability by
6.54 to 7.55 percentage points on average. Removing the lowest-scored state changed it by
0.030 to 0.046 percentage points. The highest-scored removal produced a larger absolute
logit change for 98.17% to 99.75% of sample-and-fit pairs, depending on the gap.

These results describe how the model reads its recurrent states. The LSTM state at a
given bin can encode activity from earlier bins. Because the remaining weights are
renormalized, the change in score reflects both the removed weight and the difference
between that state and the remaining weighted context.

## Reproduction

For Figure 3 and the state-removal analysis, use the [attention replay instructions](reproduction.md#attention-replay)
with either experiment ZIP. This is the only published analysis that needs a new forward
pass through the checkpoints. We reproduced the saved probabilities exactly on the original
RTX 4080 SUPER. CPU replay exceeded the strict probability tolerance in all 12 fits.

For a new [primary experiment](reproduction.md#run-the-primary-experiment), use the same
device and numerical environment that produced the test predictions. The
[follow-up commands](reproduction.md#attention-calibration-and-bootstrap) keep the
regenerated tables and plot in `outputs/reproduced_reports/`.
