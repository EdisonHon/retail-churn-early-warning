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

A customer-level bootstrap qualifies the first finding. The sequence-model advantage over
both baselines is statistically resolved at 30 days, but not at 0 or 7 days, where the 95%
intervals include zero. No model's AP change from gap zero was distinguishable from zero.
See the [significance analysis](docs/significance_analysis.md).

![Primary test average precision and changes from the 0-day gap](reports/figures/primary_test_ap_by_gap.png)

| Analysis | Main finding | Results and methods |
|---|---|---|
| Primary experiment | The sequence-model AP advantage persisted across all four gaps. | [AP table](reports/tables/primary_test_average_precision.csv) · [Supporting metrics](reports/tables/primary_test_supporting_metrics.csv) · [Protocol](docs/primary_experiment.md) |
| No clipping | Removing the weekly feature caps preserved all six AP ranks at every gap. | [Comparison](reports/tables/no_clipping_test_comparison.csv) · [Methods](docs/no_clipping_sensitivity.md) |
| Expanded cohort | Training on customers with at least one purchase day increased LSTM and Attention-LSTM AP on the original test cohort at every gap. | [Comparison](reports/tables/expanded_cohort_test_comparison.csv) · [Methods](docs/expanded_cohort_sensitivity.md) |
| Inactivity horizons | LSTM and Attention-LSTM ranked in the top two among the four tested models at all 30-, 60-, and 90-day horizons and at gaps of 0, 14, and 30 days. | [Comparison](reports/tables/label_horizon_test_comparison.csv) · [Methods](docs/label_horizon_sensitivity.md) |
| Significance | At 30 days every sequence model beat both baselines with a 95% interval above zero. At 0 and 7 days none did. | [Intervals and p-values](reports/tables/primary_test_significance.csv) · [Methods](docs/significance_analysis.md) |
| Expanded cohort, six models | Adding GRU and CNN-LSTM left the ranking of the original four models intact. Training on all active customers raised the AP of all four sequence models on the original customers. | [Comparison](reports/tables/expanded_cohort_test_comparison_six_models.csv) · [Methods](docs/expanded_cohort_sensitivity.md#six-model-extension) |
| Temporal attention | The four most recent available observation bins received 58.9% to 73.2% of the mean attention weight. | [Profiles](reports/figures/attention_weight_profiles.png) · [Weight table](reports/tables/attention_weight_profiles.csv) · [Readout probe](reports/tables/attention_readout_ablation.csv) · [Methods](docs/attention_analysis.md) |
| Hyperparameter search | Repeating the primary search on the expanded cohort changed no model's test AP by more than 0.0035, and the sequence models still beat both baselines at every gap. | [Comparison](reports/tables/expanded_cohort_hyperparameter_search.csv) · [Methods](docs/hyperparameter_search.md) |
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

To verify saved results without retraining, download the ZIP and its SHA-256 file from the
[GitHub Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/reproducibility-081cf36).
Follow the instructions in the ZIP's `REPRODUCTION_PACKAGE.md`.

The [reproduction guide](docs/reproduction.md) covers installation, dataset preparation,
a small validation run, the full primary experiment, and every follow-up analysis. It also shows
how to keep a fresh run's configuration lock and regenerated results under `outputs/`.
The [primary protocol](docs/primary_experiment.md) describes the search grid, seeds, and test audit.
To verify the saved extended results in Colab or rerun the fits on a hosted GPU, use the
[Colab notebook](notebooks/retail_churn_colab.ipynb) described in the [notebooks readme](notebooks/README.md).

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
is distributed under CC BY 4.0. A clone includes the code and aggregate results. Raw workbooks,
processed customer data, per-sample predictions, checkpoints, and course submission files are
local artifacts.
