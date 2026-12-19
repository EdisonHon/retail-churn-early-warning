# Probability Calibration on the Primary Test Set

The analysis uses the saved [primary test predictions](primary_experiment.md#held-out-test-and-reporting)
for six models, four warning gaps, and 64 physical fits. Logistic Regression contributes one
fit per gap. Each other model contributes the three fitted seeds 4776, 4777, and 4778. Each
fit scores 6,927 matched test samples, with 1,677 positives (24.21%). The analysis uses the
saved probabilities of inactivity over the 60-day target window.

## Measures and binning

- **Brier score** is the mean squared difference between the saved probability and the binary
  label. Each physical fit's recomputed score is checked against the saved primary metric.
- **Expected calibration error (ECE)** averages the absolute gap between mean probability and
  observed positive rate across bins, weighted by each bin's share of the test samples.
- **Mean probability minus prevalence** gives the direction and size of the aggregate error.
  Positive values indicate that the mean probability exceeds the observed rate.

The bins have a fixed width of 0.1. They include their lower boundary, and the final bin also
includes 1. Empty bins have zero counts and blank rates. ECE uses the occupied bins and is
computed per physical fit before averaging across seeds. Its value depends on the binning
scheme. The [metric table](../reports/tables/primary_test_calibration.csv) reports means and
sample standard deviations across fitted seeds. Logistic Regression has blank seed SDs.

The reliability figure uses the mean probability and observed rate from fitted seeds with an
occupied bin. Marker size grows with the mean bin count across all fitted seeds. The dotted
diagonal marks equal predicted and observed rates. The
[bin table](../reports/tables/primary_test_calibration_bins.csv) provides the seed-level counts
and rates for all ten bins, including sparsely populated extremes.

![Reliability curves for all six models at the four primary warning gaps](../reports/figures/primary_test_reliability.png)

## Findings

The mean predicted probability exceeded the observed rate for all 24 model-gap combinations.
The excess ranged from 8.18 percentage points for CNN-LSTM at gap zero to 18.50 percentage
points for Logistic Regression at gap 30. These differences describe the original test
period and the saved probability estimates.

CNN-LSTM had the lowest mean ECE at all four gaps (8.18 to 10.08 percentage points) and the
lowest mean Brier score at 0, 7, and 14 days. At 30 days, Attention-LSTM had the lowest mean
Brier score (0.16864), with CNN-LSTM at 0.16876. The seed SDs and bin counts provide context
for small differences and for points based on few test samples.

## Reproduction

Use the [original Release](reproduction.md#original-release) or the completed
[primary experiment](reproduction.md#run-the-primary-experiment). The script audits the
saved predictions and regenerates the metrics and bin counts for Tables 2 and B1 and the
reliability plot for Figure B1 under `outputs/reproduced_reports/`.

```powershell
python scripts/analyze_calibration.py --reports-root outputs/reproduced_reports
```
