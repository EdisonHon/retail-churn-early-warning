# No-Clipping Sensitivity

This comparison uses the fixed 60-day inactivity target, the established cohort, and the
original 45 training, 10 validation, and 9 test weeks. Both weekly input variants have the
same observation windows, row identifiers, customer-target keys, and labels. For each gap,
the no-clipping variant retains the same `log1p` transformations and fits its own scaler
using the training rows. It omits the 99.9th-percentile caps on the four selected features.

LSTM, GRU, CNN-LSTM, and Attention-LSTM use their
[locked primary model configurations](../configs/primary_selected.yaml) at 0, 7, 14, and 30
days, each with reporting seeds 4776, 4777, and 4778. This gives 48 new sequence fits.
The selected training epoch maximizes validation AP. The classification cutoff maximizes
validation F1, with the higher cutoff winning ties. The new validation checkpoints and
cutoffs are frozen before scoring the test rows. Logistic Regression and XGBoost use
their original tabular test results as references in both sets of rankings.

## Reproduction

From the repository root, use the existing model inputs and the completed
[primary experiment](primary_experiment.md). For a fresh run, pass the selection and table
paths from the [reproduction guide](reproduction.md#no-clipping).

```powershell
python scripts/run_no_clipping.py plan
python scripts/run_no_clipping.py fit --device cuda
python scripts/run_no_clipping.py freeze --device cuda
python scripts/run_no_clipping.py test --device cuda
python scripts/run_no_clipping.py report
```

The fit command checks alignment of the two input variants and resumes matching completed
fits. The freeze command replays each checkpoint on validation, checks its saved scores
and cutoff, and records its checksum. The test command uses the completed variant-specific
manifest. Checkpoints and per-sample predictions are local artifacts under
`outputs/experiments/robustness/no_clipping/`.

The [paired comparison table](../reports/tables/no_clipping_test_comparison.csv) uses equal
weight for the three matched seeds in each model-gap group. Differences are no-clipping
minus primary, and the SD columns are sample standard deviations of those paired
differences. Positive AP change indicates improved ranking performance. Positive Brier
change indicates increased squared probability error. AP ranks use the six model means
at each gap and the same two tabular references.

## Findings

Across the 16 sequence model and gap combinations, mean paired AP changes lie between
−0.000150 and +0.000143. Both extremes occur for GRU, at 7 days and 0 days respectively.
The ordering of the six models is identical at all four gaps, with Attention-LSTM ranked
first throughout. All four sequence models retain higher mean AP than both tabular
baselines at every gap. Mean paired Brier changes range from −0.000025 to +0.000052.
Together, these results support the primary comparisons under both preprocessing variants.
