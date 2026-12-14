# How Early Can Retail Customer Inactivity Be Predicted?
## A Leakage-Aware Comparison of Sequential Neural Networks

**Authors:** Edison Hon and Jiachen Tu

## 1. Introduction

Customer churn is difficult to define in non-contractual retail because customers do not formally
cancel a subscription; they simply stop purchasing. We study this problem as **future purchase
inactivity** and ask not only whether inactivity can be predicted, but how early a useful warning
can be issued. Using the public UCI Online Retail II transaction dataset [1], we compare
hand-engineered tabular baselines with four neural sequence models under a strictly chronological,
leakage-aware evaluation.

For a weekly prediction date \(T\), a customer is labeled inactive when no valid purchase occurs
in the fixed 60-day target window \([T,T+59]\). A warning gap \(g\in\{0,7,14,30\}\) restricts the
model to the 90-day observation window \([T-g-90,T-g-1]\). Because the target window and eligible
customer-target pairs are held fixed across gaps, the experiment measures how performance
degrades when the same outcome must be predicted earlier. Our main questions are: (i) do neural
sequence models improve on logistic regression and XGBoost with RFM/trend features; (ii) which
architecture is most robust as the warning gap increases; and (iii) does attention provide useful
temporal interpretation in sparse retail histories?

## 2. Related Work

RFM summaries are a standard representation of retail behavior; the Online Retail data were
originally studied using RFM-based customer segmentation [1]. Such aggregation is compact but can
hide whether purchasing activity is accelerating, declining, or intermittent. Mena et al. [2]
showed that LSTMs applied to sequential RFM variables can outperform regularized logistic
regression in churn prediction. Equihua et al. [3] modeled retail inter-purchase times with a
recurrent survival framework, emphasizing censoring and the ambiguity of churn in
non-contractual settings. CASPR [4] instead used Transformer representations of general customer
activity sequences for downstream tasks including churn.

These studies motivate sequence learning, but they do not answer our early-warning question on a
public retail benchmark. We isolate warning time from outcome definition by pairing each customer
and target date across gaps. We also compare LSTM [5], GRU [6], CNN-LSTM, and an attention-LSTM
based on additive attention [7] using identical weekly inputs and chronological splits. This makes
architectural differences easier to interpret than comparisons that change feature construction,
customer cohorts, or target periods between models.

## 3. Method and Experimental Plan

After removing transactions without customer IDs, cancellations and non-positive transactions
are excluded from future purchase labels but retained as historical behavioral features. The
primary cohort requires at least two distinct purchase days in a common eligibility window. Our
audit yields 63,891 customer-target pairs over 80 weekly anchors and 2,825 established customers.
For each gap, the input is a \(13\times8\) sequence: an initial six-day bin followed by twelve
seven-day bins, with purchase invoices, purchase days, product-day variety, quantity, revenue,
cancellation invoices, return value, and recency.

Let \(\mathbf{X}_{i,T,g}\in\mathbb{R}^{13\times8}\) denote the history for customer \(i\). The
binary target is

\[
y_{i,T}=\mathbb{1}\left[\sum_{t=T}^{T+59}\operatorname{purchase}_{i,t}=0\right],
\qquad
\hat p_{i,T,g}=f_\theta(\mathbf{X}_{i,T,g}).
\]

We will compare logistic regression and XGBoost on RFM and trend features against LSTM, GRU,
CNN-LSTM, and attention-LSTM classifiers. Neural models receive the same weekly tensor, hidden
size search space, optimization budget, and early-stopping rule. Heavy-tailed quantity, revenue,
product-variety, and return features will be clipped at training-set 99.9th percentiles and
log-transformed; all scaling parameters are fit on training data only. A no-clipping sensitivity
run will test whether conclusions depend on this treatment.

Evaluation is chronological. After two eight-anchor purge intervals, 45 target weeks are used for
training, 10 for validation, and the final 9 for testing; their 60-day label windows do not
overlap. Average precision is the primary metric because class prevalence changes over time. We
also report ROC-AUC, precision, recall, F1, Brier score, and calibration, using three random seeds.
Comparisons will use identical customer-target pairs at every gap. Robustness checks will include
all active customers, 30-/90-day inactivity horizons, and the no-clipping preprocessing variant.
We expect sequence models to improve early-warning recall when recent behavioral trajectories
matter, but strong XGBoost performance would indicate that sparse retail histories are adequately
captured by RFM and trend features.

## References

[1] D. Chen. *Online Retail II*. UCI Machine Learning Repository, 2012.

[2] C. G. Mena, A. De Caigny, K. Coussement, K. W. De Bock, and S. Lessmann. Churn
prediction with sequential data and deep neural networks: A comparative analysis. 2019.

[3] J. P. Equihua, H. Nordmark, M. Ali, and B. Lausen. Modelling customer churn for the
retail industry in a deep learning based sequential framework. 2023.

[4] P.-J. Chen, S. Bhatnagar, S. Goyal, D. K. Kowalczyk, and M. Shrivastava. CASPR:
Customer Activity Sequence-based Prediction and Representation. 2022.

[5] S. Hochreiter and J. Schmidhuber. Long short-term memory. *Neural Computation*, 1997.

[6] K. Cho et al. Learning phrase representations using RNN encoder-decoder for statistical
machine translation. 2014.

[7] D. Bahdanau, K. Cho, and Y. Bengio. Neural machine translation by jointly learning to
align and translate. 2015.

