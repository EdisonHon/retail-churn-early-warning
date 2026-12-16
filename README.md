# Retail Customer Churn Early Warning: Comparing Models Across Lead Times

**COMS 4776 · Edison Hon and Jiachen Tu**

We use UCI Online Retail II transactions to predict 60 days of purchase inactivity. We compare
Logistic Regression and XGBoost on RFM and trend features with LSTM, GRU, CNN-LSTM, and
Attention-LSTM on weekly sequences. The main experiment uses warning gaps of 0, 7, 14, and 30 days.

- **Review the results** in the figure and tables below. The aggregate files are tracked in Git.
- **Run the project** with the [reproduction guide](docs/reproduction.md), which starts with a clean
  clone and includes a short data-and-model check and the full experiment commands.

## Results

All four sequence models beat both tabular baselines on average precision (AP) at each primary
warning gap. Attention-LSTM had the highest mean AP at all four gaps. At 30 days it reached
**0.4740 AP**, compared with **0.4332 AP** for Logistic Regression, the stronger tabular baseline
at that gap. XGBoost had the highest mean recall under a 10% weekly alert budget at 0, 7, and 14 days.

The paired customer bootstrap reports unadjusted 95% intervals for individual contrasts.
At 30 days, all eight sequence-versus-baseline intervals were above zero.
At 14 days, only Attention-LSTM against Logistic Regression was above zero. All eight
baseline comparisons at both 0 and 7 days included zero. The 12 AP changes from gap zero
for the four sequence models also included zero. See the [significance analysis](docs/significance_analysis.md).

![Primary test average precision and changes from the 0-day gap](reports/figures/primary_test_ap_by_gap.png)

| Analysis | Main finding | Results and methods |
|---|---|---|
| Primary experiment | The sequence-model AP advantage persisted across all four gaps. | [AP table](reports/tables/primary_test_average_precision.csv) · [Supporting metrics](reports/tables/primary_test_supporting_metrics.csv) · [Protocol](docs/primary_experiment.md) |
| No clipping | Removing the weekly feature caps preserved all six AP ranks at every gap. | [Comparison](reports/tables/no_clipping_test_comparison.csv) · [Methods](docs/no_clipping_sensitivity.md) |
| Expanded cohort | Training on customers with at least one purchase day increased LSTM and Attention-LSTM AP on the original test cohort at every gap. | [Comparison](reports/tables/expanded_cohort_test_comparison.csv) · [Methods](docs/expanded_cohort_sensitivity.md) |
| Inactivity horizons | LSTM and Attention-LSTM ranked in the top two among the four tested models at all 30-, 60-, and 90-day horizons and at gaps of 0, 14, and 30 days. | [Comparison](reports/tables/label_horizon_test_comparison.csv) · [Methods](docs/label_horizon_sensitivity.md) |
| Customer bootstrap | At 30 days all eight comparisons against the baselines had unadjusted 95% intervals above zero. | [Intervals and p-values](reports/tables/primary_test_significance.csv) · [Methods](docs/significance_analysis.md) |
| Expanded cohort, six models | Adding GRU and CNN-LSTM left the ranking of the original four models intact. Training on all active customers raised the AP of all four sequence models on the original customers. | [Comparison](reports/tables/expanded_cohort_test_comparison_six_models.csv) · [Methods](docs/expanded_cohort_sensitivity.md#six-model-extension) |
| Temporal attention | The four most recent available observation bins received 58.9% to 73.2% of the mean attention weight. | [Profiles](reports/figures/attention_weight_profiles.png) · [Weight table](reports/tables/attention_weight_profiles.csv) · [Readout probe](reports/tables/attention_readout_ablation.csv) · [Methods](docs/attention_analysis.md) |
| Hyperparameter search | Repeating the primary search on the expanded cohort changed test AP by at most about 0.0035. All four sequence models still scored above both baselines at every gap. | [Comparison](reports/tables/expanded_cohort_hyperparameter_search.csv) · [Methods](docs/hyperparameter_search.md) |
| Probability calibration | Mean predicted inactivity exceeded the observed test rate at every model and gap. CNN-LSTM had the lowest fixed-bin calibration error at each gap. | [Reliability curves](reports/figures/primary_test_reliability.png) · [Metrics](reports/tables/primary_test_calibration.csv) · [Bins](reports/tables/primary_test_calibration_bins.csv) · [Methods](docs/calibration_analysis.md) |

## Experimental design

For each Monday target start `T`, a sample is positive when the customer makes no valid purchase
from `T` through `T + 59`. A gap of `g` days uses the 90-day observation window
`[T - g - 90, T - g - 1]`. All four gaps use the same customer-target pairs and labels. Primary
eligibility requires at least two distinct purchase days in the shared 30-day-gap observation window.

Each split is chronological. There are 45 training, 10 validation, and 9 test target weeks.
Eight weeks are purged at each boundary so adjacent splits have disjoint label windows.
The tabular models use 15 features. The sequence models use 13 observation bins and eight
features. The first bin spans six days and each remaining bin spans seven days.
Hyperparameter selection and decision thresholds use validation data. The test evaluator uses
frozen checkpoints and thresholds. AP is the primary metric in this offline evaluation.
See the [temporal framing](docs/temporal_framing.md) and [input and split audit](docs/model_input_audit.md).

## Reproduce the project

- **Verify the original experiments.** The [original Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/reproducibility-081cf36)
  contains the data, frozen fits, and saved predictions for the primary experiment and its original follow-up analyses.
- **Verify the added analyses.** The [extended Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/extended-analyses-c530802)
  contains the attachments needed to regenerate the bootstrap, six-model expanded-cohort, and
  hyperparameter-search tables. Download the experiment ZIP, its SHA-256 file, and
  [screening_scores.yaml](https://github.com/EdisonHon/retail-churn-early-warning/releases/download/extended-analyses-c530802/screening_scores.yaml) for the 96 validation screening scores.

The [reproduction guide](docs/reproduction.md#verify-saved-results) identifies the checkout, assets,
and commands for each verification path. It also documents installation and fresh training runs.
The [Colab notebook](notebooks/retail_churn_colab.ipynb) can regenerate all three extended
tables with the screening score attachment available in the runtime.

## Repository layout

| Path | Contents |
|---|---|
| [`src/retail_churn/`](src/retail_churn/) | Data preparation, features, models, training, and evaluation |
| [`scripts/`](scripts/) | Commands for building data, fitting models, auditing predictions, and generating results |
| [`configs/`](configs/) | Data settings, experiment design, and the published model selection |
| [`tests/`](tests/) | Automated checks |
| [`notebooks/`](notebooks/) | The Colab notebook for running the extended analyses on a hosted GPU |
| [`docs/`](docs/) | Reproduction instructions, methods, and data audits |
| [`reports/final/`](reports/final/) and [`reports/proposal/`](reports/proposal/) | Draft final report and the proposal |
| [`reports/tables/`](reports/tables/) and [`reports/figures/`](reports/figures/) | Published aggregate results |
| `data/` and `outputs/` | Local datasets, checkpoints, thresholds, prediction files, and run receipts |

## Data source

The [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
is distributed under CC BY 4.0. A clone includes the code, aggregate results, proposal, and
report draft. The Releases distribute the data, per-sample predictions, and checkpoints.
