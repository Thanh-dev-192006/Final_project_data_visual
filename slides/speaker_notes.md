# Speaker Notes — 15-Slide Minimalist Defence Presentation

Target: ~10 min (130 wpm)

---

## Slide 1 — Cover (~45 words)
Good morning, everyone. Today I present my project: Logistic Regression Comes Close to XGBoost in Telecom Churn Prediction. In the next ten minutes, I ask whether a complex tree ensemble actually beats a simple linear model when a retention team works under a fixed outreach budget.

## Slide 2 — Research Questions (~92 words)
Customer churn means subscribers cancelling their service. In our dataset, 26.5 percent of customers churn. Because retention teams contact only a limited share of subscribers monthly, we need models that rank the riskiest customers first. That drives two questions. RQ1: across ten-fold cross-validation and a held-out test set, does XGBoost rank churners better overall than logistic regression? RQ2: when outreach is capped at the top k percent of customers (5 to 50 percent), does XGBoost catch meaningfully more churners than a linear model?

## Slide 3 — Data & Cleaning (~95 words)
We start with 7,043 customer records, including 1,869 churners (26.5 percent). Before any analysis, a stratified 80-20 split (seed 42) locks away 1,409 test rows, leaving 5,634 training rows for exploration and cross-validation. Only 11 missing values appear—all in total charges at tenure zero, with zero churners—so we set them to zero. Across 19 predictors, we merge redundant no-service labels into No and keep all 22 duplicate profiles at the true 26.5 percent rate, noting 13 test rows match a training row.

## Slide 4 — EDA 1: Contract & Internet Segments (~95 words)
Exploratory checks on the 5,634 training customers show churn concentrates heavily in two clear segments, shown here with 95 percent Wilson confidence bars around each rate. On the left, month-to-month customers churn at 42.7 percent, compared with 11.1 percent on one-year contracts and only 2.9 percent on two-year contracts. On the right, fiber-optic subscribers churn at 42.1 percent—more than double the 18.7 percent rate for DSL and nearly six times the 7.2 percent rate for customers with no internet service at all. Both splits sit far from the 26.5 percent average.

## Slide 5 — EDA 2: Tenure & Monthly Charges (~90 words)
Tenure and monthly bills tell a consistent story. In panel a, churn peaks early in the first three months and drops steadily over six years, staying well below the 26.5 percent average after year two. In panel b, the density curves compare monthly bills for customers who stayed versus those who left. Churned customers pay noticeably higher monthly charges, with a median of 79.95 compared with 64.40 for stayers—largely because fiber-optic plans carry higher monthly fees.

## Slide 6 — EDA 3: Interaction Heatmaps (~95 words)
Next, these two heatmaps connect our exploratory patterns directly to model behaviour. In panel a, switching from DSL or no internet to fiber optic raises churn sharply inside every contract column—from 18.2 to 55.1 percent on month-to-month, and from 2.1 to 18.6 percent on one-year plans. Because that risk shifts smoothly in the same direction across columns, an additive linear model captures it well. In panel b, tenure mainly separates churners inside month-to-month contracts, falling from 54.4 to 27.7 percent, while longer contracts stay low everywhere.

## Slide 7 — From Customer Profile to Contact List (~98 words)
How do customer profiles become a retention call list? Both predictive machine-learning models read 19 predictors and output a churn risk score from zero to one. A fixed 0.50 score cutoff flags unequal lists—22.5 percent of test customers under logistic regression versus 21.1 percent under XGBoost—confounding ranking quality with list size. Instead, we sort customers from highest to lowest risk score and contact the top k percent, comparing both models fairly under the same staffing budget.

## Slide 8 — Two Scoring Engines (~100 words)
Here is how the two scoring engines differ conceptually. On the left, logistic regression combines the 19 predictors in one weighted linear sum and maps it through a smooth S-curve, controlled by just one regularisation setting, C equal to 70.17. On the right, XGBoost uses six structural settings selected by five-fold inner cross-validation. Crucially, cross-validation chose 379 single-split trees—depth one—at a 0.05 learning rate. Because depth-one trees never split on two variables at once, XGBoost bends individual predictors into steps without feature interactions, acting additively like logistic regression.

## Slide 9 — Fair Validation & Metrics for 26.5% Churn (~110 words)
To avoid data leakage, numeric scaling for logistic regression runs strictly inside cross-validation pipelines across ten stratified folds on the 5,634 training rows, while 1,409 test rows stay locked until the end. Why skip plain accuracy? Predicting nobody churns already scores 73.5 percent accuracy while missing every churner. Instead, three metrics fit 26.5 percent churn: PR-AUC, measuring precision-recall ranking above a 0.265 random baseline; cumulative gains, showing the share of churners caught per budget; and recall at top k percent, measuring how many churners a fixed outreach list captures.

## Slide 10 — RQ1 Results (~90 words)
For RQ1, panel a shows the solid orange logistic regression and dashed blue XGBoost cumulative-gains curves overlapping across ten-fold cross-validation. At a 20 percent budget, logistic regression captures 51.2 percent of churners versus 50.8 percent for XGBoost. Panel b shows fold differences in PR-AUC and ROC-AUC. Across ten folds, XGBoost leads by just 0.0068 in PR-AUC, smaller than the 0.0118 fold standard deviation. Caveat: the single test set shows a 0.0399 PR-AUC gap across 374 churners, reflecting split noise while ROC-AUC stays tiny.

## Slide 11 — RQ2 Results (~98 words)
For RQ2, this sweep tests 46 equal budgets (5 to 50 percent) across ten-fold cross-validation. Negative values below zero favour logistic regression; positive values favour XGBoost. Mean recall difference stays within minus 0.0040 to plus 0.0120 across the sweep—34 positive budgets, 11 negative, one tie at 33 percent, and eight sign changes. Because 45 of 46 one-standard-deviation bands include zero—only k equals 25 percent clears zero—differences sit within the noise.

## Slide 12 — Model Validation 1: Top 20% Test Confusion (~85 words)
Checking the held-out test set at a realistic 20 percent outreach budget confirms this parity in concrete customer counts. Out of 1,409 test customers and 374 actual churners, logistic regression catches 186 churners and XGBoost catches 187—a difference of just one single customer. Meanwhile, default XGBoost before setting selection actually trailed default logistic regression in cross-validation PR-AUC, 0.633 versus 0.664, showing that XGBoost needs careful configuration simply to match the linear baseline.

## Slide 13 — Model Validation 2: Drivers & Tenure Fit (~90 words)
We also inspect why both models agree. In panel a, permutation checks on the test set show both models rely on the same top signals: internet service, tenure, contract, and monthly charges. Logistic regression shows larger drops because correlated billing features share weight across its linear sum. In panel b, both models track observed test churn cleanly across tenure groups, with XGBoost following the steep 0-to-12-month drop slightly closer—50.8 versus 47.8 percent against 55.6 percent observed—thanks to its step-shaped splits.

## Slide 14 — Findings, Recommendation & Limits (~112 words)
Three takeaways close the study. First, for RQ1, XGBoost leads by 0.0068 cross-validation PR-AUC, smaller than fold variation, while the test PR-AUC gap reflects split noise across 374 churners. Second, for RQ2, recall flips sign eight times across budgets and catches 186 versus 187 churners at a 20 percent budget. Third, deploy logistic regression for transparency and simplicity, picking top k percent by call-centre capacity—top 10, 20, and 30 percent yield 28, 50, and 65 percent recall at 74, 66, and 57 percent precision. Four limits apply: one snapshot without formal hypothesis tests, no cost or value model, 13 matching test rows, and asymmetric search without nested cross-validation.

## Slide 15 — References (~35 words)
Here are the five primary sources supporting our dataset, tree-boosting baseline, imbalance metrics, class-balance preservation, and linear-versus-tree comparison, with the complete bibliography provided in the accompanying paper. Thank you, and I welcome your questions.
