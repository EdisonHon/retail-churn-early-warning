# Reproduce the experiments

The [README](../README.md#results) links directly to the saved aggregate results. To run the
experiments, follow the sections below from a clean clone. The commands use PowerShell and run
from the repository root. Each Python command uses the checkout's virtual environment directly.

## Verify saved results

Download the ZIP and its companion SHA-256 from the corresponding Release. Compare the
ZIP's SHA-256 with the checksum file and extract it into the root of the chosen checkout.
Install the Python environment below before running the verification commands.

| Saved results | Package and checkout | Verification |
|---|---|---|
| Primary experiment and original follow-up analyses | [Original Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/reproducibility-081cf36) at `081cf36` | Use `REPRODUCTION_PACKAGE.md` inside the ZIP. The attention analysis replays the saved checkpoints. |
| Customer bootstrap and six-model expanded cohort | [Extended Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/extended-analyses-c530802) with verification code at `c08cf20` or a revision containing it | Use the commands below or the [Colab notebook](../notebooks/README.md). |
| Expanded-cohort hyperparameter search | The same extended package and checkout, plus [screening_scores.yaml](https://github.com/EdisonHon/retail-churn-early-warning/releases/download/extended-analyses-c530802/screening_scores.yaml) from the Extended Release | Recompute the configuration choices from the 96 validation AP values and audit the selected fits against the saved test predictions. |

To verify the three extended tables, check out `c08cf20` or a revision containing the
verification code, then extract the extended ZIP into that checkout. Save the separately
downloaded `screening_scores.yaml` in the checkout root or set `$ScreeningScores` to its path.
From the repository root, run the following commands.

```powershell
$ReviewTables = 'outputs/release_verification/tables'
$ScreeningScores = './screening_scores.yaml'
$LockedRun = 'outputs/experiments/robustness/expanded_cohort_six_models_v2'
& $RepoPython scripts/significance_tests.py --table "$ReviewTables/primary_test_significance.csv"
& $RepoPython scripts/run_expanded_cohort.py report --model-set six --table "$ReviewTables/expanded_cohort_test_comparison_six_models.csv"
& $RepoPython scripts/search_expanded_hyperparameters.py report --locked-output $LockedRun --screening-summary $ScreeningScores --table "$ReviewTables/expanded_cohort_hyperparameter_search.csv"
```

The commands audit and use saved predictions. Compare the generated CSVs with the
[published tables](../reports/tables/). See the
[tuning verification notes](hyperparameter_search.md#verify-the-published-table-with-saved-results)
for details on the screening summary and the locked comparison run.

## Install

Replace `YOUR_REPOSITORY_URL` with the repository URL or a local Git repository path.

```powershell
git clone "YOUR_REPOSITORY_URL" retail-churn-early-warning
Set-Location retail-churn-early-warning
python -m venv .venv
$RepoPython = Join-Path $PWD '.venv/Scripts/python.exe'
& $RepoPython -m pip install -e '.[dev,models]'
```

Choose one PyTorch installation. The CUDA option uses the [pinned wheel](../requirements-torch.txt)
from the published experiments. Use the CPU option for a machine without compatible NVIDIA CUDA.
Carry the chosen `$Device` into the later commands.

```powershell
# NVIDIA CUDA 12.8
& $RepoPython -m pip install -r requirements-torch.txt
$Device = 'cuda'
```

```powershell
# CPU
& $RepoPython -m pip install 'torch==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu
$Device = 'cpu'
```

```powershell
& $RepoPython -m pip check
& $RepoPython -m pytest -q
```

### Published results environment

The published experiments used Windows 11 x64, Python 3.14.6, and an NVIDIA GeForce RTX 4080 SUPER.
The main package versions are listed below. The install command resolves the
ranges in [pyproject.toml](../pyproject.toml). Package versions, device, and numerical backends can
affect fresh model fits and their validation scores.

| Package | Published results version |
|---|---|
| PyTorch | 2.11.0+cu128 |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| pandas / PyArrow | 2.3.3 / 23.0.1 |
| scikit-learn / XGBoost | 1.9.1 / 3.4.1 |
| OpenPyXL / PyYAML | 3.1.5 / 6.0.3 |
| Matplotlib / pytest | 3.11.2 / 8.4.2 |

## Prepare the data

```powershell
& $RepoPython scripts/download_data.py
& $RepoPython scripts/prepare_transactions.py
& $RepoPython scripts/build_fixed_target_index.py
& $RepoPython scripts/build_weekly_sequences.py
& $RepoPython scripts/build_model_inputs.py
& $RepoPython scripts/check_model_inputs.py
& $RepoPython scripts/check_model_inputs.py --weekly-variant no_clipping
```

The download command prints the SHA-256 checksums of the UCI archive and the extracted workbook.
The published results used these files.

| File | SHA-256 |
|---|---|
| `online_retail_ii.zip` | `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` |
| `online_retail_II.xlsx` | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |

The input checks should report **38,104 train, 6,135 validation, and 6,927 test samples** for
each of the four warning gaps. Both weekly variants and the RFM table use the same `SampleID`
ordering. See the [input and split audit](model_input_audit.md) for feature definitions and label
availability diagnostics. Run `& $RepoPython scripts/audit_raw_workbook.py` for the separate
[raw workbook audit](raw_workbook_audit.md).

The input loader joins `rfm_trend_features.parquet` to `weekly_sequence_metadata.parquet` and
selects the corresponding rows from `weekly_sequence_preprocessed.npy` by `SampleID`. For a
direct view of both inputs and the labels, run the following Python from the repository root.

```python
from retail_churn.data.model_inputs import ModelInputs

batch = ModelInputs().select("train", warning_gap_days=14)
tabular, weekly, labels = batch.tabular, batch.weekly, batch.labels
```

## Run a small validation check

These commands fit one tabular baseline and one one-epoch sequence model on gap zero. Both
save validation metrics and predictions. The sequence run also saves its best checkpoint.

```powershell
& $RepoPython scripts/train_baseline.py --model logistic_regression --warning-gap-days 0
& $RepoPython scripts/train_sequence.py --model attention_lstm --warning-gap-days 0 --device $Device --max-epochs 1
& $RepoPython scripts/screen_primary_models.py plan
```

The smoke runs write to `outputs/experiments/baseline_validation/` and
`outputs/experiments/sequence_validation/epoch_limit_1/`. The plan prints the 96 primary screening
jobs. Continue with the next section to produce full held-out results.

## Run the primary experiment

The screening stage fits 96 candidates and selects one configuration per model using mean
validation AP across gaps. The final-fit stage reuses the winning seed-4776 runs and adds 40
fits at seeds 4777 and 4778. See the [primary experiment protocol](primary_experiment.md) for the
complete search space, early stopping, and threshold policy.

```powershell
$PrimaryRun = 'outputs/experiments/primary_60_day'
$Selection = Join-Path $PrimaryRun 'reproduced_selection.yaml'
$RunLock = Join-Path $PrimaryRun 'frozen_validation_runs.json'
$RunReports = 'outputs/reproduced_reports'

& $RepoPython scripts/screen_primary_models.py run --device $Device
& $RepoPython scripts/lock_primary_configs.py --selection $Selection
& $RepoPython scripts/fit_primary_validation.py run --selection $Selection --device $Device
& $RepoPython scripts/freeze_primary_validation.py --selection $Selection --device $Device
& $RepoPython scripts/evaluate_primary_test.py --lock $RunLock --device $Device
& $RepoPython scripts/check_primary_test.py --lock $RunLock
& $RepoPython scripts/summarize_primary_test.py --lock $RunLock --reports-root $RunReports
```

Use the same `$Selection` in every downstream command that accepts it. The checked-in
[published selection](../configs/primary_selected.yaml) includes full-precision validation
scores. The lock compares these scores as well as the selected hyperparameters, so a fresh
screening run writes its own selection under `outputs/`. Define a fresh selection path when
starting a different screening run.

The frozen checkpoint manifest records the validation cutoff and checksum for each reporting
slot. The test audit should verify **72 reporting slots and 64 physical prediction files**.
The regenerated main tables and figure go to `$RunReports`. The branch retains the originally
published aggregates under `reports/`.

## Run the follow-up analyses

Run these blocks after the primary test audit. Keep `$RepoPython`, `$Device`, `$Selection`, and
`$RunReports` from the preceding sections.

### Attention, calibration, and bootstrap

The attention analysis replays the frozen Attention-LSTM checkpoints. The calibration and
bootstrap analyses use the saved primary test probabilities. See the methods for
[attention](attention_analysis.md), [calibration](calibration_analysis.md), and the
[customer bootstrap](significance_analysis.md).

```powershell
& $RepoPython scripts/analyze_attention.py --device $Device --reports-root $RunReports
& $RepoPython scripts/analyze_calibration.py --reports-root $RunReports
& $RepoPython scripts/significance_tests.py --table "$RunReports/tables/primary_test_significance.csv"
```

### No clipping

```powershell
& $RepoPython scripts/run_no_clipping.py fit --selection $Selection --device $Device
& $RepoPython scripts/run_no_clipping.py freeze --selection $Selection --device $Device
& $RepoPython scripts/run_no_clipping.py test --selection $Selection --device $Device
& $RepoPython scripts/run_no_clipping.py report --selection $Selection --table "$RunReports/tables/no_clipping_test_comparison.csv"
```

### Expanded cohort

The default commands select the original four-model run. Use the following commands
for the six-model extension. Both runs share the prepared expanded-cohort inputs.

```powershell
& $RepoPython scripts/run_expanded_cohort.py build
& $RepoPython scripts/run_expanded_cohort.py fit --model-set six --selection $Selection --device $Device
& $RepoPython scripts/run_expanded_cohort.py freeze --model-set six --selection $Selection --device $Device
& $RepoPython scripts/run_expanded_cohort.py test --model-set six --selection $Selection --device $Device
& $RepoPython scripts/run_expanded_cohort.py report --model-set six --selection $Selection --table "$RunReports/tables/expanded_cohort_test_comparison_six_models.csv"
```

### Expanded-cohort hyperparameter search

This stage repeats the primary hyperparameter search on the expanded cohort. It needs the
completed expanded-cohort run from the previous section. See the
[search methods](hyperparameter_search.md).

```powershell
& $RepoPython scripts/search_expanded_hyperparameters.py plan
& $RepoPython scripts/search_expanded_hyperparameters.py screen --device $Device
& $RepoPython scripts/search_expanded_hyperparameters.py lock
& $RepoPython scripts/search_expanded_hyperparameters.py changed
& $RepoPython scripts/search_expanded_hyperparameters.py fit --device $Device
& $RepoPython scripts/search_expanded_hyperparameters.py freeze --device $Device
& $RepoPython scripts/search_expanded_hyperparameters.py test --device $Device
$LockedRun = "outputs/experiments/robustness/expanded_cohort_six_models"
& $RepoPython scripts/search_expanded_hyperparameters.py report --locked-output $LockedRun --table "$RunReports/tables/expanded_cohort_hyperparameter_search.csv"
```

### Inactivity horizons

```powershell
& $RepoPython scripts/build_label_horizon_inputs.py
& $RepoPython scripts/run_label_horizon_validation.py fit --selection $Selection --device $Device
& $RepoPython scripts/run_label_horizon_validation.py freeze --selection $Selection --device $Device
& $RepoPython scripts/run_label_horizon_validation.py fit --gap 14 --selection $Selection --device $Device
& $RepoPython scripts/run_label_horizon_validation.py freeze --gap 14 --selection $Selection --device $Device
& $RepoPython scripts/evaluate_label_horizons.py test --selection $Selection --device $Device
& $RepoPython scripts/evaluate_label_horizons.py report --selection $Selection --table "$RunReports/tables/label_horizon_test_comparison.csv"
```

No clipping, the six-model expanded cohort, and the inactivity-horizon comparison fit 48,
64, and 90 physical models, respectively. See the
[no-clipping](no_clipping_sensitivity.md), [expanded-cohort](expanded_cohort_sensitivity.md), and
[inactivity-horizon](label_horizon_sensitivity.md) notes for the comparison rules.

## Find the outputs

| Path | Contents |
|---|---|
| `data/raw/`, `data/interim/`, `data/processed/` | Downloaded workbook and the cleaned and prepared inputs |
| `outputs/metrics/` | Data-quality, temporal framing, and dataset audits |
| `outputs/experiments/primary_60_day/` | Screening and final fits, selection and validation locks, and held-out prediction files |
| `outputs/experiments/robustness/` | Sensitivity checkpoints, validation locks, prediction files, and metrics |
| `outputs/reproduced_reports/` | Tables and figures regenerated on this machine |
| [Published tables](../reports/tables/) and [figures](../reports/figures/) | Checked-in aggregates for reviewing the reference experiment |

## Clean checkout verification

On December 14, 2026, a fresh local clone of code revision `d7bf813` was tested on Windows 11
x64 with Python 3.14.6 and a new virtual environment. The documented CPU install used
PyTorch 2.11.0+cpu, NumPy 2.5.5, PyYAML 6.0.5, and scikit-learn 1.10.0.

| Check | Observed result |
|---|---|
| Installation and tests | `pip check` passed. All 54 tests passed. scikit-learn 1.10.0 emitted a `FutureWarning` for Logistic Regression's `C` parameter. |
| Dataset download and rebuild | Both UCI checksums matched. Rebuilt metadata and RFM values matched the original row order and values, as did the raw, standard, and no-clipping weekly arrays. The expanded-cohort and matched-horizon input builders also passed. |
| Small CPU validation run | Logistic Regression and one-epoch Attention-LSTM each produced 6,135 aligned validation predictions. The saved Attention-LSTM checkpoint reproduced its validation probabilities. |
| Local selection path and job plans | A separate check using the archived screening artifacts generated a local lock and used it to plan downstream fits. The study plans covered 96 primary screening runs and 48, 40, and 90 sensitivity fits. |

This verifies the installation, inputs, smoke runs, and configuration handoff from a fresh clone.
The published test aggregates are from the separately audited full CUDA experiments.
