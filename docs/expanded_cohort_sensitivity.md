# Expanded-Cohort Sensitivity

The expanded cohort requires at least one distinct purchase day in the shared eligibility
window. The established cohort in the primary experiment requires at least two. The same
45 training, 10 validation, and 9 test target weeks are used for both cohorts, including
the original purge boundaries and the fixed 60-day inactivity label.

The larger dataset has 97,108 training rows, 18,153 validation rows, and 17,694 test rows per
warning gap. The dataset build verifies that all 255,564 established rows, including the purge
weeks and all four gaps, retain their original keys, labels, observation windows, and raw
features. Each warning gap uses weekly scaling and clipping fitted on the expanded training
rows. Logistic Regression fits its standardization on those training rows as well.

## Which comparison to use

| Question | Saved comparison |
|---|---|
| How did the four models in the first run respond to a larger cohort? | [Original four-model table](../reports/tables/expanded_cohort_test_comparison.csv) |
| How did expanded training affect all six models on the original test customers? | [Six-model extension](#six-model-extension) and [Table D2 data](../reports/tables/expanded_cohort_test_comparison_six_models.csv), column `mean_paired_ap_change_on_matched` |
| Did retuning help on the full expanded test set? | [Hyperparameter search](hyperparameter_search.md), with a separate six-model reference run for Table D3 |

## Original four-model run

Logistic Regression, XGBoost, LSTM and Attention-LSTM use their
[locked primary configurations](../configs/primary_selected.yaml) at 0, 7, 14 and 30 days.
Logistic Regression uses one deterministic fit per gap. The three other models use seeds
4776, 4777, and 4778. This gives 40 physical fits and 48 reporting slots. The validation
cutoffs and checkpoints are frozen before scoring the expanded test rows.

### Reproduction

The [original Release](reproduction.md#original-release) includes the four-model run.
For new fits, follow the [expanded-cohort instructions](reproduction.md#expanded-cohort).
After the shared inputs are built, check the four-model plan using the selection file
from your primary experiment.

```powershell
& $RepoPython scripts/run_expanded_cohort.py plan --model-set four --selection $Selection
```

The added inputs are stored under `data/processed/expanded_cohort/`. The validation and test
artifacts are under `outputs/experiments/robustness/expanded_cohort/`. The reporting step
audits both held-out results and uses the saved predictions for the paired comparison.

The [comparison table](../reports/tables/expanded_cohort_test_comparison.csv) gives AP and
positive prevalence on the full expanded test set. It also compares the primary-trained
and expanded-trained models on the same established test rows. The match uses customer,
target date, and warning gap, with exact label agreement. Each AP change on the matched
set is expanded-trained minus primary-trained at the same model, gap, and fitted seed.
Sample SD describes variation across fitted seeds. A blank SD denotes one deterministic fit.

### Findings

At each gap, the full expanded test set contains 7,471 positives among 17,694 samples
(42.22%). The matched established test set contains 1,677 positives among 6,927 samples
(24.21%). Attention-LSTM achieved the highest full-expanded mean AP at all four gaps,
ranging from 0.6335 to 0.6365. Comparisons of training on the two cohorts use the matched
set to hold the evaluation population and positive prevalence fixed.

On the matched test samples, the expanded fits increased mean AP at every gap for LSTM
(+0.0084 to +0.0133) and Attention-LSTM (+0.0010 to +0.0070). Mean AP fell at every gap
for Logistic Regression (−0.0107 to −0.0004) and XGBoost (−0.0304 to −0.0013).
Both sets of fits use the locked primary hyperparameters. Each cohort uses its own
training and validation samples.

## Six-model extension

The extension adds GRU and CNN-LSTM, so the expanded-cohort comparison covers the same six
models as the primary experiment. It refits all six models with the
[locked primary configurations](../configs/primary_selected.yaml) and the same seeds, which
gives 64 physical fits and 72 reporting slots. Both model sets use the same prepared inputs.
For [saved results](reproduction.md#extended-release), the report command audits
`outputs/experiments/robustness/expanded_cohort_six_models/` and regenerates the
[six-model table](../reports/tables/expanded_cohort_test_comparison_six_models.csv).
For [new fits](reproduction.md#expanded-cohort), pass `--model-set six` at every stage
after building the inputs.

The four-model run used an RTX 4080 SUPER. The six-model run used a Google Colab GPU.
Across the four repeated models, the largest differences were about 0.0016 AP on
the expanded test set and 0.0045 AP on the matched set. The ordering of the four models is unchanged on the full
expanded test set.

All four sequence models score higher full-expanded AP than both baselines at every gap
(0.627 to 0.637 against 0.597 to 0.608). Attention-LSTM has the highest full-expanded AP at
7, 14, and 30 days. At 0 days, GRU is 0.0001 AP higher than Attention-LSTM. On the matched
established test rows, training on the expanded cohort raises the mean AP of all four
sequence models at every gap: GRU by 0.0103 to 0.0216, CNN-LSTM by 0.0057 to 0.0158, LSTM by
0.0084 to 0.0133, and Attention-LSTM by 0.0010 to 0.0070. Both baselines have lower
mean AP on the matched test rows at every gap. The Logistic Regression difference at 30 days
is about -0.0004 AP.
