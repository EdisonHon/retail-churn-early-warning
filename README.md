# Retail Customer Churn Early Warning: Comparing Models Across Lead Times

**COMS 4776, Fall 2026 · Edison Hon and Jiachen Tu**

This project uses UCI Online Retail II transactions to predict whether a customer will go
60 days without making a valid purchase. It compares two RFM and trend baselines with four
weekly sequence models at warning gaps of 0, 7, 14, and 30 days.

## Research Questions and Experimental Design

1. Do LSTM, GRU, CNN-LSTM, and Attention-LSTM outperform Logistic Regression and XGBoost on
   RFM (recency, frequency, monetary) and trend features?
2. How do model performance and rankings change as the warning gap grows?

For each Monday target start `T`, the label is 1 if the customer makes no valid purchase from
`T` through `T + 59`, inclusive. A gap of `g` days puts the warning date at `T - g`. The 90-day
observation window runs from `T - g - 90` through `T - g - 1`. The same customer-target pairs and
labels are used across gaps. The primary cohort requires at least two distinct purchase days
in the shared 30-day-gap eligibility window.

The chronological split retains 45 training weeks, 10 validation weeks, and 9 test weeks.
Eight target weeks at each boundary are purged from fitting and evaluation to keep adjacent
label windows disjoint. Average precision is the primary model comparison metric. See
[Temporal Framing](docs/temporal_framing.md) for the full design and
[Model Input Audit](docs/model_input_audit.md) for split counts and quality checks.

## Project Status

Data preparation, temporal framing, both model input formats, and validation runs for all six
models are implemented. The primary held-out test and aggregate reporting are complete.
The [experiment configuration](configs/experiment.yaml) and
[proposal draft](reports/proposal/proposal_draft.md) describe the planned comparisons.

## Quick Start

From the repository root, create a virtual environment and install the project and test tools.
These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

The data pipeline, Logistic Regression, and shared metrics use the base Python dependencies.
Install the models extra with `python -m pip install -e ".[dev,models]"` to run XGBoost and its
tests. Install PyTorch separately to run the sequence models and their tests.
[requirements-torch.txt](requirements-torch.txt) pins the Windows CUDA 12.8 wheel verified on
an RTX 4080 SUPER. The validated local stack used Python 3.14.6 and PyTorch 2.11.0+cu128.

## Reproduce the Model Inputs

Run the preparation commands in order from the repository root.

| Command | What it produces |
|---|---|
| `python scripts/download_data.py` | Downloads and extracts the Online Retail II workbook under `data/raw/`. |
| `python scripts/audit_raw_workbook.py` | Summarizes coverage, transaction quality, and customer activity in the raw workbook. |
| `python scripts/prepare_transactions.py` | Writes cleaned transaction and invoice-event Parquet files under `data/interim/` and records cross-sheet deduplication in the transaction audit. |
| `python scripts/build_fixed_target_index.py` | Writes the index of matched customer-target-gap samples, with a fixed label for each customer and target date. |
| `python scripts/build_weekly_sequences.py` | Writes raw weekly sequences, sample metadata, the feature schema, and the split audit. |
| `python scripts/build_model_inputs.py` | Writes the RFM and trend table, two transformed weekly arrays, and the fitted preprocessing parameters. |

If the processed inputs are already available, validate them in place.

```powershell
python scripts/check_model_inputs.py
python scripts/check_model_inputs.py --weekly-variant no_clipping
```

The check reports the active sample counts and how many warning weeks start before the
preceding split's labels are fully available. To get both feature representations and their
binary labels in the same row order, open the inputs once and then select a split and gap.

```python
from retail_churn.data.model_inputs import ModelInputs

inputs = ModelInputs()
training = inputs.select("train", warning_gap_days=14)
tabular, weekly, labels = training.tabular, training.weekly, training.labels
```

The saved files below live under `data/processed/`. Configured paths are listed in
[data.yaml](configs/data.yaml).

| File | How to use it |
|---|---|
| `weekly_sequence_metadata.parquet` | Select one `WarningGapDays` value and an active `Split`. Keep the `SampleID` row key and read labels from `Label`. |
| `rfm_trend_features.parquet` | Join the 15 tabular features to the metadata by `SampleID`. |
| `weekly_sequence_preprocessed.npy` | Read the primary `13 × 8` tensors by `SampleID`. |
| `weekly_sequence_no_clipping.npy` | Read the sensitivity variant by the same ID. It retains log transforms and uses its own training-fit scaler. |
| `weekly_preprocessing_parameters.json` | Inspect the parameters fitted on training rows for each gap and variant. |

The arrays retain purge rows so that `SampleID` remains the row index for every representation.
Use only the feature columns or tensors as model inputs. The 13 weekly bins include weeks
without purchases. The first bin spans six days, and the remaining bins span seven days each.

## Run the Tabular Baselines

Use the same prepared inputs for both commands. Each command fits one model for one warning gap
and evaluates the validation split. The seed defaults to `4776`.

```powershell
python scripts/train_baseline.py --model logistic_regression --warning-gap-days 0
python scripts/train_baseline.py --model xgboost --warning-gap-days 0
```

Logistic Regression standardizes the RFM and trend features using training rows and uses the
original balanced class weights. XGBoost uses the raw tabular features and retains the boosting
iteration with the highest validation average precision. Both models select the probability
cutoff by validation F1, with the higher cutoff preferred on ties. Recall at 5% and 10% assigns
each target week its own alert budget.

Each run directory under `outputs/experiments/baseline_validation/` records the model settings,
validation predictions, threshold, and metrics. A completed model/gap/seed directory is
preserved when the same command is repeated.

## Run the Sequence Models

Use the prepared weekly inputs and train a single gap at a time. These commands verify the
end-to-end workflow with a two-epoch budget on CUDA. Use `--device cpu` for a CPU run.

```powershell
python scripts/train_sequence.py --model lstm --warning-gap-days 0 --device cuda --max-epochs 2
python scripts/train_sequence.py --model gru --warning-gap-days 0 --device cuda --max-epochs 2
python scripts/train_sequence.py --model cnn_lstm --warning-gap-days 0 --device cuda --max-epochs 2
python scripts/train_sequence.py --model attention_lstm --warning-gap-days 0 --device cuda --max-epochs 2
```

LSTM and GRU classify the final hidden state. CNN-LSTM applies a width-three convolution
across adjacent weeks before the LSTM and keeps all 13 time steps. Attention-LSTM computes
additive attention over the 13 LSTM hidden states and classifies their weighted sum.
`AttentionLSTMClassifier.forward_with_attention` returns one weight per week for each sample.

All four models use AdamW and unweighted binary cross-entropy with logits. The default
budget is 40 epochs, with early stopping after six epochs without an improvement in
validation average precision. The validation predictions and F1 cutoff come from the
restored best checkpoint.

Run directories under `outputs/experiments/sequence_validation/` store the settings, epoch
history, best model weights, validation predictions, and metrics. Runs with an explicit
epoch limit are stored under a separate `epoch_limit_<epochs>/` directory.

## Primary Experiment

See the [primary experiment protocol](docs/primary_experiment.md) for the approved offline
split, candidate grid, seed schedule, validation locks, and held-out evaluation. Use
`python scripts/screen_primary_models.py plan` or `python scripts/screen_primary_models.py status`
to inspect the screening matrix and its progress.

### Primary test results

All four sequence models achieved higher mean test AP than both tabular baselines at all four
warning gaps. Attention-LSTM ranked first at every gap. At 30 days it reached 0.4740 AP,
0.0408 above Logistic Regression, the stronger tabular baseline at that gap. From 0 to 30
days, LSTM gained 0.0018 AP and XGBoost lost 0.0362 AP.

![Test average precision and paired changes by warning gap](reports/figures/primary_test_ap_by_gap.png)

The [AP table](reports/tables/primary_test_average_precision.csv) contains all 24 model-gap means,
seed standard deviations, ranks, and differences from the table baselines. The
[supporting metrics](reports/tables/primary_test_supporting_metrics.csv) include Brier score
and weekly alert recall. XGBoost had the highest mean Recall@10% at 0, 7, and 14 days.

### Attention analysis

Attention-LSTM allocated 58.9% to 73.2% of mean attention weight to the four latest
observation bins across the four warning gaps. Its output was more sensitive to removing the
highest-weighted recurrent state than the lowest-weighted state. See the
[methods, figure, and tables](docs/attention_analysis.md).

### Probability calibration

Mean predicted inactivity exceeded the 24.21% observed test rate for every model and
warning gap. CNN-LSTM had the lowest mean fixed-bin calibration error at all four gaps.
See the [reliability figure, metric tables, and methods](docs/calibration_analysis.md).

### No-clipping sensitivity

Removing the weekly feature caps preserved all six AP ranks at every warning gap. The
mean paired changes for the four sequence models ranged from −0.000150 to +0.000143 AP.
See the [sensitivity notes](docs/no_clipping_sensitivity.md) and the
[paired comparison table](reports/tables/no_clipping_test_comparison.csv).

### Expanded-cohort sensitivity

Requiring one purchase day raised the test positive rate from 24.21% to 42.22%.
Attention-LSTM led the four tested models at every warning gap on the expanded test set.
On the original test samples, the expanded fits increased AP at every gap for LSTM and
Attention-LSTM and decreased AP at every gap for both tabular baselines.
See the [sensitivity notes](docs/expanded_cohort_sensitivity.md) and the
[paired comparison table](reports/tables/expanded_cohort_test_comparison.csv).

### Inactivity-horizon sensitivity

The 30-, 60-, and 90-day labels share one calendar and the same 3,091 test samples per
warning gap. The test positive rates are 47.46%, 25.91%, and 16.98%, respectively. LSTM and
Attention-LSTM occupied the top two test AP ranks among the four tested models at every
horizon and evaluated gap (0, 14, and 30 days). See the
[sensitivity notes](docs/label_horizon_sensitivity.md) and
[test comparison table](reports/tables/label_horizon_test_comparison.csv).

## Repository Layout

| Path | Purpose |
|---|---|
| [`src/retail_churn/`](src/retail_churn/) | Reusable data preparation, temporal splits, and feature construction, with packages for models, training, and evaluation. |
| [`scripts/`](scripts/) | Command-line entry points for data preparation and model validation. |
| [`configs/`](configs/) | Data paths, experiment settings, and per-model starting configurations. |
| [`tests/`](tests/) | Automated checks for data preparation, date boundaries, and input alignment. |
| [`docs/`](docs/) | Methods and audit notes, including the [raw workbook audit](docs/raw_workbook_audit.md) and [literature review](docs/literature_review.md). |
| [`reports/`](reports/) | Public-facing proposal draft and space for selected aggregate tables and figures. |
| [`notebooks/`](notebooks/) | Exploratory analysis and presentation. |
| `data/` and `outputs/` | Local datasets, audits, and experiment artifacts. |

## Data Source

The [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
is distributed under CC BY 4.0. Raw workbooks, processed customer-level data, per-sample
predictions, checkpoints, and course submission copies are kept local.
