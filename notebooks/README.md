# Verify the extended analyses in Colab

[Notebook](retail_churn_colab.ipynb) · [Report index](../docs/README.md) · [Local verification](../docs/reproduction.md#verify-saved-results)

The default run uses a CPU and the published predictions. It checks three result tables
without fitting any models. For the primary AP table and the other analyses, see the
[local instructions](../docs/reproduction.md#verify-saved-results).

## Run the notebook

1. Download [retail_churn_colab.ipynb](retail_churn_colab.ipynb) and open it using
   **File → Upload notebook** in [Google Colab](https://colab.research.google.com/).
2. While the repository is private, use a GitHub account with repository access. Add a
   fine-grained token to Colab Secrets as `GITHUB_TOKEN` and enable notebook access.
   Limit the token to `EdisonHon/retail-churn-early-warning` with read-only access to
   repository contents. Keep it out of code and outputs. Public downloads use anonymous
   access when available.
3. Choose **Runtime → Run all**. Leave `RUN_TRAINING` and `SAVE_TO_DRIVE` off for verification.
   The notebook downloads the ZIP, checksum and `screening_scores.yaml` from the
   [extended Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/extended-analyses-c530802).
   No manual upload of validation scores is needed.

## What the notebook checks

The notebook uses the merged code at [`ac59e4f`](https://github.com/EdisonHon/retail-churn-early-warning/commit/ac59e4fb05e26d4742eb9c1b749c71ff1e738bf2).
It checks the source revision, the SHA-256 digests of the experiment ZIP and score file,
and the hashes in the package manifest. Each run starts with a fresh source directory.
Verified downloads can be reused within the runtime.

| Report | Verification | Expected output |
|---|---|---|
| Tables C1 and C2 | Recompute 2,000 paired customer bootstrap samples from the primary predictions. | [44 contrasts](../reports/tables/primary_test_significance.csv) |
| Table D2 | Audit the six-model expanded cohort and compare fits on the original customers. | [24 model and gap combinations](../reports/tables/expanded_cohort_test_comparison_six_models.csv) |
| Table D3 | Use all 96 validation AP values to check configuration selection, then audit the comparison against the second six-model run. | [24 model and gap combinations](../reports/tables/expanded_cohort_hyperparameter_search.csv) |

Each regenerated CSV must match the committed file after normalizing line endings.
A successful run prints **Verified all three extended tables against their committed references.**
The final cell downloads `retail_churn_colab_results.zip` with the three CSVs and `source.txt`,
which records the commit, Release tag and both digests.

## Optional settings

- **Save to Drive.** Set `SAVE_TO_DRIVE` to `True` to save the results ZIP to My Drive.
- **Run new fits.** Select a GPU runtime and enable `RUN_TRAINING` to rerun the expanded
  cohort and its hyperparameter search. The notebook keeps the new runs separate from
  the published results and adds their tables, screening records and scores to the ZIP.
  Fresh fits may vary with the GPU and software versions.
