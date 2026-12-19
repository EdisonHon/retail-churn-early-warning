# Literature Map

This note covers the papers selected for the [proposal](../reports/proposal/proposal.pdf).
See Section 2 of the [final report](../reports/final/final_report.pdf) for the full discussion
and the [BibTeX file](../reports/references.bib) for the proposal references.

## Closest application papers

### Mena et al. (2019)

- Paper: [Churn Prediction with Sequential Data and Deep Neural Networks: A Comparative
  Analysis](https://arxiv.org/abs/1909.11114)
- Uses sequential RFM variables and an LSTM for churn prediction in financial services.
- Reports that sequence-aware LSTM representations improve over regularized logistic regression.
- Relevance: strongest direct motivation for comparing aggregated RFM baselines with sequence
  models.
- Difference: our study uses public non-contractual retail data, compares four sequence
  architectures, and measures performance for paired early-warning gaps.

### Equihua et al. (2023)

- Paper: [Modelling Customer Churn for the Retail Industry in a Deep Learning Based Sequential
  Framework](https://arxiv.org/abs/2304.00575)
- Models inter-purchase time and censoring with recurrent survival models on retail data.
- Relevance: establishes why retail churn is ambiguous and why purchase timing should be modeled
  sequentially.
- Difference: their primary outcome is individual survival/time-to-next-purchase; ours is a fixed
  60-day inactivity target with explicit 0/7/14/30-day early-warning comparisons.

### Chen et al. (2022), CASPR

- Paper: [Customer Activity Sequence-based Prediction and
  Representation](https://arxiv.org/abs/2211.09174)
- Uses a Transformer to learn generic representations from timestamped customer activities for
  several downstream business tasks.
- Relevance: supports treating transaction histories as sequences rather than relying only on
  task-specific aggregates.
- Difference: our goal is a controlled architecture comparison on a small, sparse public retail
  dataset rather than large-scale self-supervised representation learning.

## Dataset and architecture references

- [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), DOI
  `10.24432/C5CG6D`.
- Hochreiter and Schmidhuber, [Long Short-Term
  Memory](https://doi.org/10.1162/neco.1997.9.8.1735), 1997.
- Cho et al., [Learning Phrase Representations using RNN
  Encoder-Decoder](https://arxiv.org/abs/1406.1078), 2014.
- Bahdanau, Cho, and Bengio, [Neural Machine Translation by Jointly Learning to Align and
  Translate](https://arxiv.org/abs/1409.0473), 2014/2015.

## Contribution of the comparison

We hold each customer, target date and label fixed while moving the observation cutoff
backward. This separates changes in lead time from changes in the outcome or test population.
The [paired customer bootstrap](significance_analysis.md) addresses two distinct questions.
How far apart are the models at a given gap? How much does a given model's AP change
when we warn earlier? The [results guide](README.md#check-one-result-by-hand) works through
both comparisons for Attention-LSTM.
