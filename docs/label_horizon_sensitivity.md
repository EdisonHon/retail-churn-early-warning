# Inactivity-Horizon Sensitivity

For horizon `H`, a customer is positive if no valid purchase occurs from `T` through
`T + H - 1`, inclusive. The 30-, 60-, and 90-day inputs use the established cohort, the same
90-day observation windows, and the same 0-, 7-, 14-, and 30-day warning gaps. The first valid
purchase on or after `T` determines all three labels. A positive 90-day label implies a
positive 60-day label, which implies a positive 30-day label.

## Matched calendar

The last valid purchase is on 2011-12-09. The last Monday with a complete 90-day label is
2011-09-05. The matched calendar keeps the primary experiment's validation and test start
dates, moves overlapping weeks from the preceding splits into the two purge intervals, and
keeps target weeks through 2011-09-05. Each purge interval contains 12 target weeks. The
target windows of adjacent active splits are disjoint. At longer warning gaps, some warning
dates precede full availability of the previous split's labels, as in the primary offline
evaluation.

| Split | Target dates | Weeks | Samples per gap |
|---|---|---:|---:|
| Train | 2010-04-05 to 2011-01-10 | 41 | 33,359 |
| Validation | 2011-04-11 to 2011-05-16 | 6 | 3,475 |
| Test | 2011-08-15 to 2011-09-05 | 4 | 3,091 |

| Inactivity horizon | Positive test samples per gap | Test positive rate |
|---|---:|---:|
| 30 days | 1,467 | 47.46% |
| 60 days | 801 | 25.91% |
| 90 days | 525 | 16.98% |

## Input preparation

From the repository root, follow the [primary input preparation](../README.md#reproduce-the-model-inputs)
and then run these commands.

```powershell
python scripts/build_label_horizon_inputs.py
python scripts/build_label_horizon_inputs.py --check-only
```

The output directory is `data/processed/label_horizons/`. Each `horizon_*d/` subdirectory has
its own `data.yaml` and sample metadata. The three configs reference the same RFM table and
weekly array. RFM values and raw weekly sequences come from the retained primary rows. The weekly
clip limits and scaling are fitted per gap on the common training rows, then frozen for all
three horizons. Purge rows remain in the index and the model loader selects active rows by
split and warning gap.

The input checks verify the dataset checksums, label nesting, exact paired keys across
horizons, and agreement between the matched 60-day test labels and the original primary test
labels. The local receipt records the source and output checksums, target dates, and sample
and positive counts for each split and horizon.
