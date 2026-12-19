# Retail Customer Churn Early Warning: Comparing Models Across Lead Times

**COMS 4776 · Edison Hon and Jiachen Tu**

[Final report (PDF)](reports/final/final_report.pdf) · [Proposal (PDF)](reports/proposal/proposal.pdf) · [Report tables and figures](docs/README.md) · [Reproduction guide](docs/reproduction.md)

Can a retailer identify customers at risk of **60 days without a purchase** a month in
advance? We compared six models on UCI Online Retail II. Each model scored the same
customers for the same 60-day period, with 0, 7, 14 or 30 days of advance notice.
We use inactivity as a measure of churn because transactions alone cannot tell us
whether someone has left permanently.

## Results

**All four sequence models ranked above both tabular baselines at every gap.**
Attention-LSTM had the highest average precision (AP) across seeds in all four comparisons.
Moving the warning 30 days earlier reduced its test AP by 0.0052, from 0.4792 to 0.4740.
Logistic Regression, the stronger tabular baseline at 30 days, scored 0.4332.

| Mean test AP | 0 days | 7 days | 14 days | 30 days |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4534 | 0.4536 | 0.4427 | 0.4332 |
| XGBoost | 0.4560 | 0.4574 | 0.4492 | 0.4198 |
| LSTM | 0.4668 | 0.4712 | 0.4728 | 0.4686 |
| GRU | 0.4749 | 0.4669 | 0.4695 | 0.4656 |
| CNN-LSTM | 0.4695 | 0.4679 | 0.4704 | 0.4661 |
| Attention-LSTM | **0.4792** | **0.4824** | **0.4792** | **0.4740** |

AP measures how well the scores rank inactive cases near the top of the list. Higher is
better. Giving everyone the same score yields 0.2421 AP because 1,677 of the 6,927 test
customer–date pairs were inactive. The [full table](reports/tables/primary_test_average_precision.csv)
includes variation across three seeds. Logistic Regression has one deterministic fit per gap.

![Mean test AP and change from gap zero for all six models](reports/figures/primary_test_ap_by_gap.png)

- **How certain is the difference?** At 30 days all eight network–baseline comparisons
  had positive [95% bootstrap intervals](docs/significance_analysis.md). The interval for
  Attention-LSTM's own change from 0 to 30 days was −0.0332 to +0.0220. These unadjusted
  intervals leave the cost of earlier warning uncertain.
- **What if contact capacity is limited?** At 30 days, contacting the top 5% each week
  captured 13.10% of inactive cases with Attention-LSTM. With a 10% budget, GRU led at
  22.44%. XGBoost led at that budget for the three shorter gaps.
  [Weekly recall and other metrics](reports/tables/primary_test_supporting_metrics.csv)

The [robustness checks](docs/README.md#robustness-checks) show that removing feature caps
left every rank unchanged. Expanding training eligibility improved all four networks on
the original test customers. The [results guide](docs/README.md) also covers calibration,
attention, retuning and alternative inactivity periods.

## Experimental design

For a Monday target start `T` and gap `g`, the model uses 90 days of activity ending on
`T − g − 1`. The label is 1 if there is no valid purchase from `T` through `T + 59`.
For all four gaps, eligibility requires at least two distinct purchase days in the
30-day-gap observation window.

- **Inputs.** Logistic Regression and XGBoost use 15 features covering recency, frequency,
  monetary value (RFM) and trends. The four networks use 13 time bins with eight features
  each. Weeks without purchases remain in the sequence.
- **Selection.** We fit each gap separately and select one configuration per model by mean
  validation AP across gaps. We freeze checkpoints and validation F1 thresholds before testing.
- **Timing.** We use 45 training, 10 validation and 9 test weeks, with eight weeks removed
  at each boundary. This keeps label windows disjoint. Some early warnings precede the
  availability of all prior labels, so the comparison is offline.

[Window definitions](docs/temporal_framing.md) · [Input and split audit](docs/model_input_audit.md) · [Training and evaluation](docs/primary_experiment.md)

## Reproduce the project

| Goal | Where to start |
|---|---|
| Read the results without installing anything | Open the [final report](reports/final/final_report.pdf) and use the [table and figure index](docs/README.md) to find the corresponding CSVs and plots. |
| Verify all results without training | Use the [extended Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/extended-analyses-c530802) on `main`. Download its ZIP, checksum and [screening_scores.yaml](https://github.com/EdisonHon/retail-churn-early-warning/releases/download/extended-analyses-c530802/screening_scores.yaml). The [CPU checks](docs/reproduction.md#verify-saved-results) cover 10 tables and 2 figures. [CUDA attention replay](docs/reproduction.md#attention-replay) adds 2 tables and 1 figure. |
| Check the three extended analyses in Colab | [Run the notebook](notebooks/README.md) on CPU. It downloads and checks the assets for the customer bootstrap, six-model expanded cohort and retuning. |
| Revisit the original experiment snapshot | Use the [original Release](https://github.com/EdisonHon/retail-churn-early-warning/releases/tag/reproducibility-081cf36) with its [tagged checkout](docs/reproduction.md#original-release). The extended package already contains these experiment files. |
| Train from scratch | Start with [installation](docs/reproduction.md#install), then [prepare the data](docs/reproduction.md#prepare-the-data). Try a [small validation run](docs/reproduction.md#run-a-small-validation-check) before the [full experiment](docs/reproduction.md#run-the-primary-experiment). |

## Repository layout

| Path | Contents |
|---|---|
| [`reports/`](reports/) | Proposal, final report, aggregate [tables](reports/tables/) and [figures](reports/figures/) |
| [`docs/`](docs/README.md) | Report index, methods, audits and reproduction instructions |
| [`configs/`](configs/) | Data settings, model grids and [selected configurations](configs/primary_selected.yaml) |
| [`src/retail_churn/`](src/retail_churn/) | Data preparation, features, models, training and evaluation |
| [`scripts/`](scripts/) and [`notebooks/`](notebooks/) | Command-line entry points and a Colab notebook for the extended analyses |
| [`tests/`](tests/) | Automated checks |
| `data/` and `outputs/` | Local data, checkpoints, thresholds and predictions populated by a Release or a fresh run |

## Data source

Daqing Chen, [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
UCI Machine Learning Repository (2012), DOI `10.24432/C5CG6D`, CC BY 4.0.
The [workbook audit](docs/raw_workbook_audit.md) describes the original transactions.
The [input audit](docs/model_input_audit.md) documents the removal of duplicate rows
across sheets and the data used for modeling.
