# Figure caption drafts

All numbers are read from `results/tables/*.csv` or computed as simple counts on `data/processed/train.csv`.
LR = logistic regression, XGB = XGBoost (both tuned). Fig 2 (concept figure, `scripts/06b_make_fig2.py`) and the final captions of all figures are in `paper/methods.tex` and `paper/results.tex`; the paper is the source of truth for caption wording.

**Fig. 1. Churn is concentrated in month-to-month, fibre-optic, electronic-check and short-tenure customers.**
Training set, n = 5,634 customers, overall churn rate 26.5% (dashed line). (a–c) Churn rate by contract type
(month-to-month 42.7%, one year 11.1%, two year 2.9%), internet service (fibre optic 42.1%, DSL 18.7%, no internet 7.2%)
and payment method (electronic check 45.7%, mailed check 19.3%, bank transfer 16.2%, credit card 14.9%); n per category is
given next to each label. (d) Tenure distribution of churned (n = 1,495) and stayed customers, each as a share of its own group
in 6-month bins; median tenure is 10 months for churned and 38 months for stayed customers.

**Fig. 3. XGBoost is slightly ahead of logistic regression across threshold-free metrics, with fold-to-fold variation comparable to the mean gain.**
(a) ROC, (b) precision–recall (dashed line = no-skill, prevalence 0.27) and (c) calibration curves (10 quantile bins) from 10-fold
out-of-fold predictions on the training set (n = 5,634, each customer predicted once); AUC, AP and Brier score are shown in the legends
(Brier: LR 0.135, XGB 0.134). (d) Per-fold improvement of XGB over LR (tuned models, 10 folds; dots = folds, ring = mean).
Sign convention: positive = XGBoost better (PR-AUC and ROC-AUC: XGB minus LR; log-loss and Brier: LR minus XGB).
Mean improvement (SD over 10 folds; folds positive): PR-AUC 0.0068 (0.0118; 8/10), ROC-AUC 0.0036 (0.0060; 8/10),
log-loss 0.0048 (0.0069; 8/10), Brier 0.0013 (0.0027; 6/10).

**Fig. 4. XGBoost's recall advantage depends on the operating point: positive at 34 of 46 budgets tested, small in magnitude, and reversing sign across k.**
(a) Precision (solid), recall (dashed) and F1 (dotted) against the decision threshold from 10-fold out-of-fold training predictions
(threshold axis stops at 0.8). (b) Improvement in recall (XGB minus LR; positive = XGBoost better) when contacting the top k%
of customers by predicted risk, k = 5–50%. Line = mean over 10 folds, band = +-1 SD, grey dotted lines = k = 10, 20, 30%.
Mean improvement ranges from -0.0040 to +0.0120 and changes sign at k = 9, 15, 16, 18, 22, 24, 33, 34, 37 and 38% (reading: conditional).
(c) Confusion matrices at the top 20% flagged (fixed in advance) on the hold-out test set (n = 1,409), same colour scale:
LR TP 186, FP 96, FN 188, TN 939; XGB TP 187, FP 95, FN 187, TN 940.

**Fig. 5. Both models rely on tenure, internet service and contract, and follow the observed drop in churn with tenure.**
(a) Permutation importance on the test set (n = 1,409): drop in PR-AUC when one original column is shuffled, mean +-1 SD over 10
repeats; features shown are the union of top 10 of either model. LR: InternetService 0.314, tenure 0.247, MonthlyCharges 0.190.
XGB: tenure 0.163, InternetService 0.076, Contract 0.070. Note: correlated billing and internet features amplify LR's single-column
permutation drops compared with XGBoost. (b) Observed churn rate and mean predicted churn probability by tenure group on the test set;
in the 0–6 month group the observed rate is 0.556 (LR 0.478, XGB 0.508), and in the 49–72 month group 0.078 (LR 0.081, XGB 0.097).
