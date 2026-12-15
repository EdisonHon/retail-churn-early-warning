# Inactivity-Horizon Sensitivity

For horizon `H`, a customer is positive if no valid purchase occurs from `T` through
`T + H - 1`, inclusive. The 30-, 60-, and 90-day inputs use the established cohort, the same
90-day observation windows, and the same 0-, 7-, 14-, and 30-day warning gaps. The first valid
purchase on or after `T` determines all three labels. A positive 90-day label implies a
positive 60-day label, which implies a positive 30-day label.

## Matched calendar

The last valid purchase is on 2011-12-09. The last Monday with a complete 90-day label is
2011-09-05. The matched calendar keeps the primary experiment's validation and test start
dates, moves overlapping weeks from the preceding splits into the two purge intervals, and
keeps target weeks through 2011-09-05. Each purge interval contains 12 target weeks. The
target windows of adjacent active splits are disjoint. At longer warning gaps, some warning
dates precede full availability of the previous split's labels, as in the primary offline
evaluation.

| Split | Target dates | Weeks | Samples per gap |
|---|---|---:|---:|
| Train | 2010-04-05 to 2011-01-10 | 41 | 33,359 |
| Validation | 2011-04-11 to 2011-05-16 | 6 | 3,475 |
| Test | 2011-08-15 to 2011-09-05 | 4 | 3,091 |

| Inactivity horizon | Positive test samples per gap | Test positive rate |
|---|---:|---:|
| 30 days | 1,467 | 47.46% |
| 60 days | 801 | 25.91% |
| 90 days | 525 | 16.98% |

## Input preparation

From the repository root, follow the [primary input preparation](reproduction.md#prepare-the-data)
and then run these commands.

```powershell
python scripts/build_label_horizon_inputs.py
python scripts/build_label_horizon_inputs.py --check-only
```

The output directory is `data/processed/label_horizons/`. Each `horizon_*d/` subdirectory has
its own `data.yaml` and sample metadata. The three configs reference the same RFM table and
weekly array. RFM values and raw weekly sequences come from the retained primary rows. The weekly
clip limits and scaling are fitted per gap on the common training rows, then frozen for all
three horizons. Purge rows remain in the index and the model loader selects active rows by
split and warning gap.

The input checks verify the dataset checksums, label nesting, exact paired keys across
horizons, and agreement between the matched 60-day test labels and the original primary test
labels. The local receipt records the source and output checksums, target dates, and sample
and positive counts for each split and horizon.

## Endpoint validation

The first comparison uses warning gaps of 0 and 30 days. It uses the same
[locked model configurations](../configs/primary_selected.yaml) for all three inactivity
horizons and refits on the matched split, including the 60-day reference.

| Model | Seeds per gap | Fits per horizon |
|---|---|---:|
| Logistic Regression | 4776 | 2 |
| XGBoost | 4776, 4777, 4778 | 6 |
| LSTM | 4776, 4777, 4778 | 6 |
| Attention-LSTM | 4776, 4777, 4778 | 6 |
| Total | | 20 |

The 60 fits use the matched training and validation rows. Each horizon has a frozen
validation manifest with 24 reporting slots. The deterministic Logistic Regression fit
at each gap supplies its other two seed slots. The freeze replays every physical checkpoint
on validation before recording the checkpoint checksum and the selected validation threshold.

Use the completed [primary experiment](primary_experiment.md) and prepared matched inputs.
For a fresh run, use the local selection and table paths in the
[reproduction guide](reproduction.md#inactivity-horizons).

```powershell
python scripts/run_label_horizon_validation.py plan
python scripts/run_label_horizon_validation.py fit --device cuda
python scripts/run_label_horizon_validation.py freeze --device cuda
```

The validation artifacts are stored under `outputs/experiments/robustness/label_horizons/`.
The runner uses separate output directories and a separate frozen manifest for each horizon.

## 14-day validation extension

The endpoint validation rankings motivated an evaluation near the middle of the gap range.
The 14-day gap was selected using validation results, before any held-out evaluation in this
horizon experiment. The extension keeps the matched split, locked model settings, and seed
schedule. Each inactivity horizon adds ten physical fits and a 12-slot validation manifest.
The combined design has 90 physical fits across the 0-, 14-, and 30-day gaps.

```powershell
python scripts/run_label_horizon_validation.py plan --gap 14
python scripts/run_label_horizon_validation.py fit --gap 14 --device cuda
python scripts/run_label_horizon_validation.py freeze --gap 14 --device cuda
```

The added fits and manifests are under `outputs/experiments/robustness/label_horizons/gap_14d/`.
Their separate output directory preserves the original endpoint locks.

## Held-out evaluation

The evaluator scores 90 physical fits from the six frozen manifests, with 108 logical
reporting slots. It uses the saved validation threshold for threshold-based metrics and
continuous probabilities for AP. Every fit is evaluated on the same 3,091 customer-target
pairs in the relevant gap, with labels defined by its horizon. Test predictions and metrics
are kept locally under each group's `test/` directory.

```powershell
python scripts/evaluate_label_horizons.py test --device cuda
python scripts/evaluate_label_horizons.py report
```

The [test comparison table](../reports/tables/label_horizon_test_comparison.csv) records
mean AP, sample SD across physical fitted seeds, test and validation ranks among the four
models, and paired AP changes from gap zero. For the matched 60-day experiment, it also
recomputes AP for the original primary fits on the same 3,091 test pairs and compares the
two sets of fits seed by seed. AP depends on positive prevalence, which differs by horizon.

## Findings

LSTM and Attention-LSTM occupied the top two mean test AP ranks in all nine horizon and
gap combinations. LSTM led at gap zero under the 30- and 60-day labels. Attention-LSTM
led in the other seven combinations, including every 14- and 30-day gap. At gap 14 both
sequence models had lower test AP than at either endpoint for each horizon.

The validation and test leaders agreed at gap 14 for all three horizons. Under the 30-day
label, the switch from LSTM at gap zero to Attention-LSTM at gap 14 occurred in both splits.
At gap 30, validation favored Logistic Regression under the 30- and 60-day labels, and test
favored Attention-LSTM. Under the 90-day label, Attention-LSTM led all three test gaps,
including gap zero where validation favored LSTM. These rankings describe four held-out
weeks. The top two test AP values differ by less than 0.005 in five of the nine combinations.
