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

Data preparation, temporal framing, the chronological split, and both model input formats are
implemented. Model training and evaluation are pending. The [experiment configuration](configs/experiment.yaml)
and [proposal draft](reports/proposal/proposal_draft.md) describe the planned comparisons.

## Quick Start

From the repository root, create a virtual environment and install the project and test tools.
These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

The data pipeline and current tests use the base Python dependencies. The planned model
dependencies are available through `python -m pip install -e ".[dev,models]"` and a separate
PyTorch install. [requirements-torch.txt](requirements-torch.txt) pins the Windows CUDA 12.8
wheel previously verified on an RTX 4080 SUPER. The validated local stack used Python 3.14.6
and PyTorch 2.11.0+cu128.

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

## Repository Layout

| Path | Purpose |
|---|---|
| [`src/retail_churn/`](src/retail_churn/) | Reusable data preparation, temporal splits, and feature construction, with packages for models, training, and evaluation. |
| [`scripts/`](scripts/) | Command-line entry points for the data pipeline. |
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