# Figure caption drafts

All numbers are read from results/tables/*.csv or computed as simple counts on data/processed/train.csv.
LR = logistic regression, XGB = XGBoost (both tuned). Fig 2 is hand-drawn and has no caption here.

**Fig. 1. Churn is concentrated in month-to-month, fibre-optic, electronic-check and short-tenure customers.**
Training set, n = 5,634 customers, overall churn rate 26.5% (dashed line). (a-c) Churn rate by contract type
(month-to-month 42.7%, one year 11.1%, two year 2.9%), internet service (fibre optic 42.1%, DSL 18.7%, no internet 7.2%)
and payment method (electronic check 45.7%, mailed check 19.3%, bank transfer 16.2%, credit card 14.9%); n per category is
given next to each label. (d) Tenure distribution of churned (n = 1,495) and stayed customers, each as a share of its own group
in 6-month bins; median tenure is 10 months for churned and 38 months for stayed customers.

**Fig. 3. XGBoost is slightly better than logistic regression on every threshold-free metric, but the PR-AUC gain is within fold-to-fold noise.**
(a) ROC, (b) precision-recall (dashed line = no-skill, prevalence) and (c) calibration curves (10 quantile bins) from out-of-fold
predictions of CV repeat 0 on the training set (n = 5,634, each customer once); Brier score in the legend (LR 0.135, XGB 0.133).
(d) Per-fold improvement of XGB over LR (tuned models, 15 folds = 5 folds x 3 repeats; dots = folds, ring = mean).
Sign convention: positive = XGBoost better (PR-AUC and ROC-AUC: XGB minus LR; log-loss and Brier: LR minus XGB).
Mean improvement (SD over folds; folds positive): PR-AUC 0.0101 (0.0106; 13/15, within noise), ROC-AUC 0.0040 (0.0034; 13/15, clear),
log-loss 0.0059 (0.0035; 13/15, clear), Brier 0.0017 (0.0016; 11/15, clear). Reading rule: clear = positive in most folds and
mean larger than the SD.

**Fig. S-3 (fig3_test). The same comparison on the hold-out test set.**
Panels a-c use test predictions (n = 1,409 customers; AP LR 0.63 vs XGB 0.67; Brier LR 0.139 vs XGB 0.135). Panel d is
identical to Fig. 3d (per-fold, training set; positive = XGBoost better). Test improvements: PR-AUC 0.0430, ROC-AUC 0.0065,
log-loss 0.0091, Brier 0.0040. The test set has about 370 churners, so single-split differences are noisy.

**Fig. 4. XGBoost's recall advantage depends on the operating point: it is positive at 34 of 46 budgets tested but changes sign four times and is small.**
(a) Precision (solid), recall (dashed) and F1 (dotted) against the decision threshold, from pooled out-of-fold training
predictions of both models (threshold axis stops at 0.8). (b) Improvement in recall (XGB minus LR; positive = XGBoost better)
when the top k% of customers by predicted risk are contacted, k = 5-50%. Ranking and recall are computed within each fold;
line = mean over 15 folds, band = +-1 SD, grey dotted lines = k = 10, 20, 30%. Mean improvement ranges from -0.0036 to +0.0111 and
changes sign at k = 10, 19, 36 and 39; the reading is "conditional". (c) Confusion matrices at the top 20% flagged (k fixed in
advance) on the test set (n = 1,409), same colour scale: LR TP 186, FP 96, FN 188, TN 939; XGB TP 190, FP 92, FN 184, TN 943.

**Fig. 5. Both models rely on tenure and internet service, and both follow the observed drop in churn with tenure.**
(a) Permutation importance on the test set (n = 1,409): drop in PR-AUC when one original column is shuffled, mean +-1 SD over 10
repeats; features shown are the top 10 of either model. LR: InternetService 0.312, tenure 0.247, MonthlyCharges 0.188.
XGB: tenure 0.157, InternetService 0.063, Contract 0.059. (b) Observed churn rate and mean predicted churn probability of each
model by tenure group on the test set; in the 0-6 month group the observed rate is 0.556 (LR 0.478, XGB 0.518), in the 49-72
month group 0.078 (LR 0.081, XGB 0.094).
