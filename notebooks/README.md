# Notebooks

Reusable experiment logic lives in `src/retail_churn`. The notebook calls the same
scripts as the [local reproduction guide](../docs/reproduction.md).

## Colab reproduction notebook

Open [retail_churn_colab.ipynb](retail_churn_colab.ipynb) and run it from the top.
For the private course repository, add `GITHUB_TOKEN` in Colab Secrets. Select only
`EdisonHon/retail-churn-early-warning` and grant **Contents: Read**. Then enable notebook
access to the secret.

The notebook downloads a source snapshot pinned to commit `c08cf20`, together with
the [extended results Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/extended-analyses-c530802).
It checks the ZIP against the uploaded SHA-256, verifies each data and experiment file against the manifest,
and opens a fresh source directory for each session. Cached ZIPs are keyed by Release
tag and checksum.

| Result | Verification |
|---|---|
| Primary customer bootstrap | Audit the frozen primary predictions and recreate the significance table. |
| Expanded cohort, six models | Audit the saved six-model results and recreate the comparison table. |
| Expanded-cohort hyperparameter search | Download [screening_scores.yaml](https://github.com/EdisonHon/retail-churn-early-warning/releases/download/extended-analyses-c530802/screening_scores.yaml), upload it to the Colab Files pane, and set `SCREENING_SUMMARY` to `/content/screening_scores.yaml` in Settings before running the notebook. |

The default uses saved results and works with a CPU runtime. Use a GPU runtime and enable
`RUN_TRAINING` to run both expanded-cohort experiments from scratch. The optional run
writes to its own output directory, and the ZIP includes the screening records and the
portable screening scores. Each execution produces a separate results ZIP with the
generated tables and their source information. Enable `SAVE_TO_DRIVE` to save it to
Google Drive.
