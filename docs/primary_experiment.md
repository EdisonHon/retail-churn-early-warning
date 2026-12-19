# Primary Experiment Protocol

This offline comparison uses the [purged chronological split](model_input_audit.md#purged-chronological-split).
There are 45 training weeks, 10 validation weeks and 9 test weeks. Each warning
gap uses 38,104 training rows, 6,135 validation rows, and 6,927 test rows. The four warning
gaps are 0, 7, 14, and 30 days, with matched customer-target pairs and labels.

For [Table 1 and Figure 2](README.md#from-a-question-to-a-result), use the
[original Release](reproduction.md#original-release) to audit saved predictions or the
[training guide](reproduction.md#run-the-primary-experiment) to fit new models.
The commands here assume `python` points to the installed project environment.

## How to count the runs

| Stage | New fits | What carries forward |
|---|---:|---|
| Validation screening | 96 | Six models × four candidates × four gaps at seed 4776. The six selected configurations give 24 winning fits across gaps. |
| Remaining seeds | 40 | Five stochastic models × four gaps × two more seeds. Logistic Regression reuses its one fit per gap. |
| Held-out test | 0 | The 24 winners and 40 additional fits produce 64 prediction files for 72 model, gap and seed combinations. |

The full primary training run therefore uses **136 fits**. Test AP uses continuous scores.
The frozen validation cutoffs apply to precision, recall and F1.

## Fixed model search

The [primary configuration](../configs/primary_experiment.yaml) defines the grid and seed
schedule. The grid is expanded on top of the starting configurations under
[configs/models](../configs/models/). The shared sequence training budget is in
[experiment.yaml](../configs/experiment.yaml).

| Model | Four candidates in tie-break order |
|---|---|
| Logistic Regression | `C` of 0.01, 0.1, 1, and 10, with L2 regularization, balanced class weights, and training-only scaling. |
| XGBoost | Tree depth of 3 or 6, then minimum child weight of 5 or 1. Shallower trees and larger minimum child weights come first. Validation AP picks the best iteration, with a limit of 500 rounds and patience of 30. |
| LSTM, GRU, CNN-LSTM, Attention-LSTM | Hidden size of 64 or 128, then learning rate of 0.001 or 0.0003. Each model uses batch size 256, dropout 0.2, AdamW, weight decay 0.0001, and unweighted binary cross-entropy with logits. Training runs for up to 40 epochs with patience of 6 on validation AP. |

The [CNN-LSTM](../src/retail_churn/models/cnn_lstm.py) convolves over time before the LSTM.
The [Attention-LSTM](../src/retail_churn/models/attention_lstm.py) learns weights over the
recurrent states of all 13 bins. Convolution width and channels, attention size and
recurrent depth stay fixed. All four networks use the [same weekly input](model_input_audit.md#neural-input).

## Screening and the first lock

1. Fit each candidate independently in each of the four warning gaps, using only the
   training split. Evaluate it on the matching validation split at seed `4776`.
   This stage has `6 × 4 × 4 = 96` fits.
2. For each model, average the candidate's validation AP across the four gaps, giving each
   gap equal weight. Choose the candidate with the highest mean. In a tie, keep the earlier
   candidate in the configured grid, which favors smaller models or stronger regularization
   before the remaining fixed ordering.
3. Record one selected configuration for each model. This is the first lock. Each gap
   keeps its own fitted weights and validation threshold.

The `plan` and `status` commands inspect the run list. The `run` command fits the
pending candidates and evaluates them on validation data.

```powershell
python scripts/screen_primary_models.py plan
python scripts/screen_primary_models.py status
python scripts/screen_primary_models.py run
```

Use `--model` and `--gap` to select subsets of validation fits. The runner checks the configured
split sizes, and it skips complete runs with matching settings. It reports conflicting run
directories for review and preserves their contents. Each completed run stores its full model
settings, protocol fingerprint, fitted checkpoint, validation predictions, threshold, and
metrics in `outputs/experiments/primary_60_day/screening/`. Sequence models also save the
training history. A run is published only after its artifacts have been written.

After all 96 runs are complete, generate the first lock in the local output directory.

```powershell
$Selection = 'outputs/experiments/primary_60_day/reproduced_selection.yaml'
python scripts/lock_primary_configs.py --selection $Selection
```

This saves the selected configuration and its full-precision validation AP for each gap.
The [published selection](../configs/primary_selected.yaml) records the original screening.
Fresh screening can produce different scores even when it selects the same configurations.
Use the local selection for the subsequent steps of the same run.

## Final validation fits and the second lock

There are three reporting seeds, `4776`, `4777`, and `4778`. Reuse each winning screening fit
for seed `4776` and fit the XGBoost and four sequence models for the other two seeds. Logistic
Regression uses one deterministic fit per gap and reuses it in the other reporting slots.
This results in 72 logical slots and 64 physical fitted models, including 40 new fits after
screening. Report Logistic Regression as deterministic when summarizing variation across
seeds.

Use the commands below to inspect, complete, and audit the additional validation fits.

```powershell
python scripts/fit_primary_validation.py plan --selection $Selection
python scripts/fit_primary_validation.py status --selection $Selection
python scripts/fit_primary_validation.py run --selection $Selection
python scripts/freeze_primary_validation.py --selection $Selection
```

The fitting entry point verifies the first lock, resumes matching runs, and saves the new
fits under `outputs/experiments/primary_60_day/final_validation/`. Use `--model` and `--gap`
to run a subset. The screening winners remain in their original directories.

For every physical fit, save the checkpoint selected by validation AP and the cutoff
that maximizes validation F1. When several cutoffs tie, keep the highest one. The freeze
command checks sample alignment, recomputes validation metrics and cutoffs, and replays
each fitted checkpoint on the validation split. It then records the checkpoint checksums
and cutoffs for all logical slots in `outputs/experiments/primary_60_day/frozen_validation_runs.json`.
The frozen manifest has the following format.

```json
{
  "primary_protocol": "<protocol fingerprint>",
  "runs": [
    {
      "model": "logistic_regression",
      "warning_gap_days": 0,
      "seed": 4776,
      "validation_run": "screening/candidate_01/logistic_regression/gap_0d/seed_4776",
      "threshold": 0.42,
      "checkpoint_sha256": "<checksum of the saved checkpoint>"
    }
  ]
}
```

The example shows one entry. The actual manifest must contain all 72 entries. The other
Logistic Regression seed slots for a gap reference the same validation directory and cutoff.

## Held-out test and reporting

The test evaluator is a distinct command. It first verifies that every slot is present,
that the configuration is shared across each model's gaps and seeds, and that the checkpoint
checksums and saved validation cutoffs match the frozen manifest. It then selects the test
rows and scores the fitted models with the frozen validation thresholds.

```powershell
python scripts/evaluate_primary_test.py --lock outputs/experiments/primary_60_day/frozen_validation_runs.json
python scripts/check_primary_test.py --lock outputs/experiments/primary_60_day/frozen_validation_runs.json
```

Use the evaluator in the held-out stage after the second lock is complete. Local test
outputs are written under `outputs/experiments/primary_60_day/test/`. The run receipt
`test_run.json` records the protocol and the input manifest SHA-256. The file
`test_metrics.csv` has one row per model, gap, and reporting seed. Each row points to the
corresponding `test_predictions.parquet` file. The eight deterministic Logistic Regression
aliases reuse their four physical prediction files.

The check command verifies that each metric row uses its frozen threshold and prediction
file, confirms row order, customer and target keys, and labels against the prepared test
split, and recomputes every metric from the saved probabilities. It reads the completed
artifacts without fitting models or running inference.

### Primary result tables and figure

Generate the aggregates from the audited test artifacts.

```powershell
python scripts/summarize_primary_test.py --lock outputs/experiments/primary_60_day/frozen_validation_runs.json --reports-root outputs/reproduced_reports
```

The [AP table](../reports/tables/primary_test_average_precision.csv) ranks models by mean held-out
AP within each gap. Equal means share a rank. Each change from gap zero pairs fits by model
and fitted seed before taking the mean. The two baseline contrasts subtract the corresponding
Logistic Regression and XGBoost mean AP at the same gap. The
[AP figure](../reports/figures/primary_test_ap_by_gap.png) shows test AP and the paired changes
from gap zero, expressed in percentage points.

The [supporting metrics table](../reports/tables/primary_test_supporting_metrics.csv) contains
ROC-AUC, Brier score, precision, recall, F1, and recall in the top 5% and 10% of each target
week. Each weekly budget is rounded up, and SampleID breaks ties in probability. Both tables
use the sample standard deviation across physical fits, with blank SD fields for the single
deterministic Logistic Regression fit at each gap. The matched test cohort has 6,927 rows
and 1,677 positive labels per gap. Public result files contain aggregate values.
