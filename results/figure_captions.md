# Figure captions

Current captions, copied from `paper/results.tex` and converted to plain markdown. Paper numbering and source files:
Fig. 1 = `figures/fig1` (`scripts/08_eda_figures.py`), Fig. 2 = `figures/fig3`, Fig. 3 = `figures/fig4`,
Fig. 4 = `figures/fig5` (the last three from `scripts/06_make_figures.py`). LR = logistic regression, XGB = XGBoost.

**Fig. 1 (`fig1`). Churn is concentrated in month-to-month and fiber-optic customers and is highest among customers in their first year of tenure (training set, n = 5,634).**
(a, b) Churn rate by contract and internet service with 95% Wilson intervals; dashed line, overall rate. (c) Churn rate by 3-month tenure group with a 95% Wilson band. (d) Monthly-charge density of churned (n = 1,495) and stayed (n = 4,139) customers, each scaled to its own group.
Key rates (train): month-to-month 42.7%, two year 2.9%, fiber optic 42.1%, no internet 7.2%.

**Fig. 2 (`fig3`). XGBoost is slightly ahead of logistic regression, by less than the variation between folds; only the test-set PR-AUC difference lies outside it.**
(a) Cumulative gains, (b) precision-recall and (c) calibration curves (10 equal-count bins) from pooled out-of-fold predictions (n = 5,634). (d) Difference in each of the 10 folds (grey dots), fold mean +-1 SD (black) and on the test set (diamond, n = 1,409); positive values favour XGBoost (for log-loss and Brier, LR - XGB).

**Fig. 3 (`fig4`). At matched contact budgets the cross-validated recall difference between XGBoost and logistic regression is small and changes sign.**
(a) Precision and recall against the threshold, 0 to 0.8 (pooled out-of-fold predictions, n = 5,634). (b) Difference in recall (XGB - LR) when the top k% of customers are contacted: mean and +-1 SD over 10 folds; dotted lines mark k = 10, 20, 30%; black dot, band above zero. (c) Confusion matrices at the top 20% of the test set (n = 1,409).

**Fig. 4 (`fig5`). Both models rank tenure and internet service among the most important predictors, and both predict the highest churn in the shortest tenure group.**
(a) Drop in test-set PR-AUC when one predictor is shuffled (mean +-1 SD over 10 repeats; n = 1,409), for the 13 predictors in either model's top 10, sorted by the larger drop. (b) Observed churn rate and each model's mean predicted probability by tenure group (test set, n = 1,409).
