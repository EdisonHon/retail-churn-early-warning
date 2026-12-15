# Notebooks

Notebooks are reserved for exploratory analysis and presentation. Reusable logic belongs in
`src/retail_churn`, and notebooks should call that package instead of duplicating pipelines.

## Colab reproduction notebook

`retail_churn_colab.ipynb` runs the extended analyses on a GPU without a local setup. It
clones the repository, downloads and verifies the reproducibility package, and then runs
these stages, each with its own switch in the settings cell.

| Step | Stage | Method note |
|---|---|---|
| 7 | Expanded cohort with all six models | [Expanded-cohort sensitivity](../docs/expanded_cohort_sensitivity.md) |
| 8 | Hyperparameter search on the expanded cohort | [Hyperparameter search](../docs/hyperparameter_search.md) |
| 9 | Customer-cluster bootstrap of the primary contrasts | [Significance](../docs/significance_analysis.md) |

Stages 7 and 8 fit models and can take an hour on a hosted GPU. The notebook writes its
tables under `reports/tables/` and downloads them with the fitted models as one ZIP at the
last step. It never pushes to GitHub. See the [reproduction guide](../docs/reproduction.md)
for running the same commands locally.
