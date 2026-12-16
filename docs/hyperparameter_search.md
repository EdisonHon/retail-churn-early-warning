# Hyperparameter Search on the Expanded Cohort

The [expanded-cohort sensitivity](expanded_cohort_sensitivity.md) reused the configurations
locked in the [primary experiment](primary_experiment.md). This analysis repeats the complete
primary search on the expanded cohort, to test whether its conclusions depend on that choice.
It uses the expanded cohort with at least one purchase day, the same 45 training, 10
validation, and 9 test target weeks, and the four candidates per model from the
[primary configuration](../configs/primary_experiment.yaml).

## Method

1. Fit every candidate of all six models in each warning gap on the expanded training rows
   and score it on the expanded validation rows. This stage has `6 x 4 x 4 = 96` fits at seed
   4776.
2. For each model, choose the candidate with the highest mean validation AP across the four
   gaps. Ties keep the earlier candidate in the grid. This is the same rule as the primary
   experiment. The choice is recorded in a selection file before any test scoring.
3. Compare each chosen candidate with the configuration locked in the primary experiment.
   A model that selects the locked candidate keeps its result from the six-model
   expanded-cohort run, because that run used the same data and configuration.
4. Refit each model that selects a different candidate with seeds 4776, 4777, and 4778 in
   every gap. This gives 12 fits per changed sequence model and 4 for Logistic Regression.
   Freeze the checkpoints and validation cutoffs before scoring the expanded test rows.

The [search table](../reports/tables/expanded_cohort_hyperparameter_search.csv) reports, for
each model and gap, the locked and searched candidate numbers, their mean validation AP on
the same expanded validation split, their mean test AP, and the test AP change. The locked
and searched test ranks use all six models. Positive AP change means the searched
configuration scored higher on the test rows.

The searched configurations are selected on validation data, so their validation AP is never
lower than the locked one. The test AP change is the comparison of interest.

## Reproduction

Use the prepared expanded-cohort inputs and the completed six-model expanded-cohort run,
which supplies the test results of the models that keep the locked configuration.

```powershell
python scripts/search_expanded_hyperparameters.py plan
python scripts/search_expanded_hyperparameters.py screen --device cuda
python scripts/search_expanded_hyperparameters.py lock
python scripts/search_expanded_hyperparameters.py changed
python scripts/search_expanded_hyperparameters.py fit --device cuda
python scripts/search_expanded_hyperparameters.py freeze --device cuda
python scripts/search_expanded_hyperparameters.py test --device cuda
python scripts/search_expanded_hyperparameters.py report --locked-output outputs/experiments/robustness/expanded_cohort_six_models
```

Use `--locked-output` to identify the six-model run used as the comparison. The
`changed` step lists the models that selected a different configuration. The
report reuses the locked results for every model that selected the same configuration.
The screening and fitting steps can resume from completed runs with matching settings.
Artifacts are stored under `outputs/experiments/robustness/expanded_cohort_search/`.

### Verify the published table with saved results

Download the ZIP, its SHA-256 file, and the separate
[screening_scores.yaml](https://github.com/EdisonHon/retail-churn-early-warning/releases/download/extended-analyses-c530802/screening_scores.yaml) attachment from the
[Extended Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/extended-analyses-c530802). The YAML contains all 96 full-precision validation AP
values across four gaps, four candidates, and six models at seed 4776.

Follow the [saved-results guide](reproduction.md#verify-saved-results) to prepare the
checkout and extract the ZIP. Save `screening_scores.yaml` in the checkout root or pass
its download path with `--screening-summary`. The published comparison uses the second
six-model run, stored in `expanded_cohort_six_models_v2`.

```powershell
$LockedRun = 'outputs/experiments/robustness/expanded_cohort_six_models_v2'
python scripts/search_expanded_hyperparameters.py report --locked-output $LockedRun --screening-summary screening_scores.yaml --table outputs/release_verification/tables/expanded_cohort_hyperparameter_search.csv
```

For a fresh search, the `lock` step writes the summary. The `export-screening` command also
creates it from the original `run_config.json` and `validation_metrics.json` pairs in the
screening directory.

## Findings

The 96 screening fits and the 40 refits were run on a Google Colab GPU. Two models kept
their locked configuration and four selected a different candidate.

| Model | Locked candidate | Searched candidate | Change | Test AP change across gaps |
|---|---:|---:|---|---|
| Attention-LSTM | 2 | 2 | None | 0.0000 at every gap |
| XGBoost | 1 | 1 | None | 0.0000 at every gap |
| Logistic Regression | 1 | 4 | `C` from 0.01 to 10 | -0.0002 to +0.0004 |
| LSTM | 3 | 4 | Learning rate from 0.001 to 0.0003 | -0.0002 to +0.0015 |
| GRU | 3 | 4 | Learning rate from 0.001 to 0.0003 | -0.0028 to +0.0035 |
| CNN-LSTM | 2 | 1 | Learning rate from 0.0003 to 0.001 | -0.0018 to -0.0011 |

Repeating the search did not change the conclusions of the expanded-cohort comparison.

- **The sequence-model advantage persisted across the tested configurations.** XGBoost
  selected the primary configuration again. Under expanded-cohort validation selection,
  all four sequence models still scored higher test AP than both baselines at every gap.
  The lowest sequence-model mean test AP was 0.6268 and the highest baseline was 0.6078.
- **Test AP changed little.** The largest change in absolute terms was an increase of
  about 0.0035 AP for GRU at 30 days.
- **Ranks among the sequence models moved slightly.** Under the locked configurations, GRU
  had the highest test AP at 0 days and Attention-LSTM at the other gaps. Under the searched
  configurations, Attention-LSTM had the highest test AP at all four gaps, and its AP is the
  same in both cases. Logistic Regression and XGBoost stayed in the last two places at every
  gap.
- **Validation and test did not always agree.** CNN-LSTM chose a candidate with a higher
  validation AP but a lower test AP at every gap. This is the expected behavior of a
  selection made on validation data.

The locked test AP in the table comes from a second six-model expanded-cohort run on the same
Colab GPU. It differs from the published [six-model table](expanded_cohort_sensitivity.md) by
at most 0.0017 AP because the fits were repeated. The locked and searched fits use the same
test samples and reporting seeds. The report audits both sets of predictions.

The search covers the expanded cohort only. The inactivity-horizon comparison still uses the
configurations locked in the primary experiment.
