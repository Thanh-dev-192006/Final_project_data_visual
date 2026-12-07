# HANDOFF — Telco Churn: Logistic Regression vs XGBoost (revised master context)

Living document. Imported by `CLAUDE.md`, so it is loaded in every session. Revised 2026-11-18 from the original handoff, and simplified 2026-11-21 (Approach 2) so code, figures, paper, and 10-minute defence match 1-to-1.

Tags: **[CONFIRMED]** user decided · **[PROPOSED]** suggested, awaiting user · **[OPEN]** unknown · **[UNVERIFIED]** not checked · **[CHANGED]** differs from earlier revisions (see changelog, section 17).

---

## 0. How to work with this user

- Reply in **Vietnamese**. Code, comments, README, paper text, figure labels in **English**.
- Direct and concise. No flattery or hype.
- Priority: **understand the problem and explain it with visuals**, not chase results. Do not add techniques not listed here without asking.
- The user must **defend every choice orally**. For each non-obvious choice give a 1–2 sentence rationale they can repeat. Prefer readable, commented code.
- Brief: "Show your understanding and how you made it, not just AI-generated content." Explain, don't just generate.
- **This document is revisable.** If something here is wrong, infeasible, or contradicted by results, say so, explain, propose a fix, and discuss before locking it in. Record accepted changes in section 17.
- Ask before: adding a technique, changing an RQ, or deciding any item in section 12.

---

## 1. Course, deliverables, grading

Course: *Research Through Data Visualisation* (FDA, NEU Hanoi), 3rd-year student. Brief: `final_individual_project_1.pdf`.

**Deliverables**
1. **Research paper**: IEEE conference style, **≤ 3,000 words main text** (references and appendices excluded), figures/tables integrated into the argument.
2. **Defence slides**: PDF (LaTeX) or PPTX, visual-first, written for an examiner who has never met the technique: Problem and RQs → Technique explained visually → Key findings → Conclusion and limits.
3. **Reproducible work**: data, code, README with reproduction steps, dependencies, key references. A reviewer must see which data, which steps generated each figure, which assumptions/checks matter.

**Rubric (100 pts, final = total/10)**

| Criterion | Pts |
|---|---|
| RQs and Methodology (RQs 10; method, procedures, checks, justified conclusions 15) | 25 |
| Technique Understanding and Explanation (correctness 15; clear explanation for a new audience 10) | 25 |
| Data Visualisation (design 10, visual evidence 10, storytelling 10) | 30 |
| Writing 5, Oral presentation 10, Oral defence incl. limitations 5 | 20 |

"You do not need the most complex technique. You need a question, a defensible process, and a clear explanation."

**Deadline: 7 Dec 2026** `[CHANGED 2026-12-07]` (originally 30 Nov 2026). Checkpoints: Proposal → Method and data → Preliminary results → Final. **[OPEN]** page limit, checkpoint dates, whether the proposal was approved with exactly these RQs, IEEE template (LaTeX vs Word).

Tool: **Python + cnsplots** (lecturer's library).

---

## 2. Topic, RQs, scope

- Customer churn prediction (binary), IBM Telco Customer Churn, **21-column version**. "Family C — Predictive ML": Logistic Regression (LR) and XGBoost.
- **RQ1:** How much does XGBoost improve over Logistic Regression in predicting churn?
- **RQ2:** Does that advantage hold when the decision threshold / operating point changes?
- Only RQ1 and RQ2.
- Contribution: a new empirical finding. Comparing two models is only meaningful at an operating point; one headline AUC can hide how the advantage varies with use.

| Contribution | Method | Evidence |
|---|---|---|
| C1: how much XGB beats LR in discrimination and calibration (RQ1) | 10-fold CV + hold-out test; PR-AUC, ROC-AUC, log-loss, Brier | paper Fig. 2 (file `fig3`), Table II |
| C2: how that advantage changes with operating point (RQ2) | threshold sweep; top-k% budget sweep & confusion matrices | paper Fig. 3 (file `fig4`), Table III |

---

## 3. Data and preprocessing

**Verified on the actual file (2026-11-18):** 7,043 rows × 21 cols; no duplicate rows or customerIDs; churn rate 26.54%; no NaN. `TotalCharges` has 11 blank strings, **all with tenure == 0 and all non-churners**.

- Drop `customerID`. Target `Churn` Yes/No → 1/0. `SeniorCitizen` already 0/1.
- **`TotalCharges` blanks [CONFIRMED: zero]:** set to 0 (no charges accrued yet). Config: `TOTALCHARGES_BLANK_STRATEGY = "zero"`.
- **"No internet service" / "No phone service" [CONFIRMED: collapse to "No"]:** `InternetService` / `PhoneService` already carry that information, so the separate level is redundant and perfectly collinear. Collapsing keeps features cleaner. Counts: 1,526 no-internet rows, 682 no-phone rows.
- One-hot encode categoricals, **same feature set for both models**. Standardise numerics **for LR only**.
- **Encoding/scaling placement:** build models as scikit-learn `Pipeline`s that take the *cleaned raw-column* DataFrame (`ColumnTransformer`: OneHotEncoder + StandardScaler for LR; OneHotEncoder only for XGB). Reasons: (a) the scaler learns statistics, so it must be fit on the training part of each fold; (b) keeping encoding in the pipeline avoids leakage and keeps `05b` permutation importance operating directly on original raw columns.
- No leakage columns in this version.
- **No SMOTE, resampling, `class_weight`, or `scale_pos_weight` [CONFIRMED]:** they distort predicted probabilities, which RQ2 depends on. Class imbalance is a stated limitation.

---

## 4. Experimental design

### 4.0 Splits and evaluation
- Stratified hold-out test **20%** (`SEED = 42`). Hyperparameters are frozen before the test set is used for anything.
- **[CHANGED 2026-11-21] Unified 10-fold OOF:** on train (`5,634` rows), evaluate with **10-fold stratified CV × 1 repeat** (`CV_FOLDS = 10`, `CV_REPEATS = 1`, `SEED = 42`). Every training customer appears **exactly once** in `results/predictions/oof_train.csv` (no `repeat` column, no non-independent overlapping repeats).
- No nested CV (scope). State in limitations: fold scores are slightly optimistic for both models because hyperparameters were tuned on the same 5,634 training rows (5-fold tuning CV).
- Save predictions: (a) OOF on train (`row, fold, y_true, LR, XGB, LR_default, XGB_default`), (b) test (`y_true, LR, XGB, LR_default, XGB_default`).

### 4.a Regularisation (must be explainable in paper and defence)
- **LR: L2 only [CONFIRMED].** Objective = log-loss + penalty on coefficient size. sklearn knob `C` = inverse penalty strength (small C = strong). Standardise first (penalty is scale-sensitive). Needed because correlated features (`TotalCharges` ≈ tenure × `MonthlyCharges`; internet add-on groups) make coefficients unstable. L2 not L1/elastic net so all features stay. **[CHANGED 2026-11-23] Finding:** tuning log-loss is flat for `C` from ~10 up to `1e4` (0.4165), and default `C = 1` gives 0.4167, so LR is effectively *unregularised* here; the penalty is not what makes LR work. Say this plainly; do not claim L2 was needed.
- **XGBoost [CONFIRMED]:** per tree `max_depth`, `min_child_weight`; per leaf `reg_lambda`; whole ensemble `n_estimators` at fixed `learning_rate = 0.05`; randomness `subsample`, `colsample_bytree`. `gamma`, `reg_alpha` left at defaults. Defence line: "limit each tree, soften each leaf, learn slowly with fixed steps".
- Regularisation affects calibration (strong L2 → under-confident; overfit deep trees → over-confident). This is why tuning uses log-loss and why it links to RQ2.

### 4.b Tuning
- **Objective for both models: log-loss [CONFIRMED].**
- **Same 5-fold stratified CV (`TUNE_CV_FOLDS = 5`) for every config and both models**; pipeline refits scaler/encoder per fold.
- **[CHANGED 2026-11-21] Symmetric tuning without early stopping inside CV:** `learning_rate` is fixed at `0.05` and `n_estimators` (50–400) is tuned directly inside the 40-trial random search (single search `SEED = 42`, no duplicate stability loop). Both LR and XGBoost follow the exact same `Pipeline.fit()` CV scoring helper, eliminating early-stopping asymmetry.

| Model | Parameter | Range |
|---|---|---|
| LR | `C` | log grid `1e-3..1e4`, 27 values (plain grid) |
| XGB | `learning_rate` | fixed `0.05` |
| XGB | `n_estimators` | `50–400` |
| XGB | `max_depth` | `1–6` |
| XGB | `subsample` | `0.5–1.0` |
| XGB | `colsample_bytree` | `0.5–1.0` |
| XGB | `min_child_weight` | `1–30` |
| XGB | `reg_lambda` | `0.1–100` (log) |

- **Baseline rows in Table 1:** default LR (`C = 1.0`) and default XGBoost (`100` trees, `max_depth = 6`, `lr = 0.3`) next to tuned versions, to show how much of XGB's gain over default comes from tuning/regularisation.
- **[CHANGED 2026-11-23] Search space widened** after the first run hit its bounds (`max_depth` 2 = lower bound, `min_child_weight` 10 = upper bound, LR `C` best next to `1e2`). [CHANGED 2026-12-07] The earlier claim that no best value sits on a bound after widening is wrong: the best `max_depth = 1` sits on the lower search bound (best `max_depth = 1`, `min_child_weight = 5`, `reg_lambda = 0.80`, `C = 70`). The winning XGBoost uses depth-1 trees (stumps) = an additive model with no interactions: say this when explaining *why* its gain is small.
- **Tuning asymmetry (stated limitation):** XGB gets 40 trials over 6 parameters, LR 27 values over 1, so XGB's selection optimism is larger. No nested CV (scope). Evidence it is small: the test-set gap (log-loss Δ +0.0078) is not smaller than the OOF gap (+0.0048).
- Pitfalls: never tune on test; best-of-many selection is optimistic, hence the hold-out test set.

---

## 5. RQ1: how much does XGBoost improve over LR?

- **Sign convention:** define **improvement of XGB over LR** so that positive always means XGB is better: for PR-AUC and ROC-AUC, Δ = XGB − LR; for log-loss and Brier, Δ = LR − XGB (lower is better). State this in Table 1 and paper Fig. 2d (file `fig3`).
- Compute Δ on the hold-out test set and per fold across the 10 stratified OOF folds (`mean_delta`, `sd_delta`, `n_folds_positive`).
- **[CHANGED 2026-11-21] Direct numerical reporting:** removed the rigid `"clear"` / `"within noise"` binary label (`give_reading`) so conclusions are stated transparently from `mean_delta ± sd_delta`, `n_folds_positive / 10`, and the per-fold dot plot (paper Fig. 2d).
- **Table 1 (threshold-free):** PR-AUC (primary; naive baseline = prevalence ≈ 0.265), ROC-AUC, log-loss, Brier. Mean ± SD over 10 folds, plus test value. Rows: `dummy`, `LR_default`, `XGB_default`, `LR`, `XGB`. Table 1b adds accuracy, precision, recall, F1 at threshold 0.5 for reference.
- **Paper Fig. 2 (file `fig3`)** `[CHANGED 2026-12-07]`: (a) cumulative gains curve (replaced the ROC overlay), (b) PR overlay, (c) calibration curves with Brier in legend (all from unified 10-fold OOF), (d) CV-vs-test dumbbell: per-fold Δ, fold mean ± 1 SD and test-set Δ.

---

## 6. RQ2: does the advantage hold when the operating point changes?

Compare tuned LR and tuned XGBoost at practical operating points rather than a single default cutoff:
1. **Same budget (top-k%):** contact the top k% of customers by predicted risk; `k ∈ {10%, 20%, 30%}` in Table 2, sweep `5%–50%` (step 1%) for paper Fig. 3b. Report recall, precision, F1, specificity, accuracy, lift. Rank-based and directly tied to retention campaign budget.
2. **Threshold 0.5:** included as a reference row in Table 2 to illustrate why comparing raw thresholds can be unequal (LR flags 22.5% of test customers vs XGB 21.1%).
*(The `recall-target` 60/70/80% branch was removed in the 2026-11-21 simplification to keep Table 2, `table2_delta`, and oral presentation unified.)*

- **Paper Fig. 3 (file `fig4`):** (a) precision and recall vs threshold (`0.01..0.80` on 10-fold OOF; F1 dropped `[CHANGED 2026-12-07]`); (b) Δ recall vs k% with mean and ±1 SD band over 10 OOF folds; (c) confusion matrices at **top 20% fixed in advance** on the test set (`n = 1,409`).
- **Reading rule:** advantage `"holds"` if mean Δ recall > 0 across all k ∈ [5%, 50%]; `"conditional"` if it changes sign across k.

---

## 7. Metrics

Confusion matrix here: TP = churner flagged; FP = flagged unnecessarily (contact cost); FN = missed churner; TN = correctly left alone.

- **Table 1:** threshold-free (section 5). **Table 1b:** threshold 0.5 reference.
- **Table 2:** per operating point (`top10pct`, `top20pct`, `top30pct`, `threshold0.5`), per model: precision, recall, F1, specificity, accuracy, lift; plus `table2_delta` with both test Δ and 10-fold OOF mean ± SD.
- Deliberately not added: MCC, kappa, G-mean, balanced accuracy.

---

## 8. Explanation / understanding

- Confusion matrix: paper Fig. 3c (the worked-example diagram was dropped).
- **Permutation importance on the test set for both models (paper Fig. 4a, file `fig5`):** drop in PR-AUC when shuffling one **original column** as a unit (repeated 10 times).
  - **Oral-defence collinearity note:** Because billing and internet variables (`InternetService`, `MonthlyCharges`, `TotalCharges`) are strongly correlated, LR (almost unregularised, see 4.a) assigns large offsetting weights across them; shuffling a single column breaks that linear cancellation and produces much larger PR-AUC drops (`InternetService` 0.314, `tenure` 0.247, `MonthlyCharges` 0.190) than XGBoost (`tenure` 0.163, `InternetService` 0.076, `Contract` 0.070), where tree splits can partially compensate through correlated surrogates.
  - Do not compare XGB gain importance with LR coefficients.
- **Churn by tenure (paper Fig. 4b):** observed churn rate vs mean predicted probability across 5 tenure bins (`0–6`, `7–12`, `13–24`, `25–48`, `49–72` months) on test — visually contrasts XGBoost's steeper early-tenure fit (`0–6`: obs `0.556`, XGB `0.508`, LR `0.478`; `7–12`: obs `0.304`, XGB `0.349`, LR `0.391`).
- *(25-row `lr_odds_ratios.csv` dropped in 2026-11-21 simplification.)*

---

## 9. Figures (cnsplots)

Python **3.12.9**, `cnsplots==0.8.0`, `183 mm` two-column IEEE width, Arial/Helvetica 6–7 pt, Okabe–Ito palette, vector PDF + PNG.

| File | Content | Tool |
|---|---|---|
| 1 | [CHANGED 2026-12-07] Data and problem (train only), file `fig1` from `scripts/08_eda_figures.py` = paper Fig. 1: (a) churn by contract, (b) by internet service (95% Wilson CIs), (c) churn by 3-month tenure group (Wilson band), (d) monthly-charge density, churned vs stayed | cnsplots |
| 2 | [CHANGED 2026-12-07] Concept diagram dropped; paper Fig. 2 is now file `fig3` (RQ1, see next row). Paper Fig. 1–4 = files `fig1`, `fig3`, `fig4`, `fig5` | none |
| 3 | [CHANGED 2026-12-07] RQ1 (10-fold OOF) = paper Fig. 2: (a) cumulative gains curve (replaces ROC), (b) PR, (c) calibration, (d) per-fold Δ dumbbell: fold mean ± 1 SD and test-set Δ | cnsplots |
| 4 | [CHANGED 2026-12-07] = paper Fig. 3. RQ2: precision and recall vs threshold (10-fold OOF), Δ recall vs k% (10-fold mean ± SD), confusion matrices at top 20% (test) | cnsplots |
| 5 | = paper Fig. 4. (a) permutation importance on test; (b) churn vs tenure with LR/XGB fits | cnsplots |

*(Supplementary `fig3_test` removed in 2026-11-21 simplification.)*

---

## 10. Repository structure

```text
Final_project_data_visual/          (repo root)
├── HANDOFF.md, CLAUDE.md, README.md, requirements.txt, config.py, run_all.sh
├── docs/superpowers/               specs/ and plans/ (design doc & plan for 2026-11-21 simplification)
├── data/raw/ (CSV + DATA_SOURCE.md)   data/processed/ (train.csv, test.csv)
├── src/        preprocess.py  models.py  metrics.py   (shared pure functions)
├── scripts/    01_prepare_data.py  02_tune_and_train.py  03_predict.py  04_rq1_metrics.py
│               05_rq2_operating_points.py  05b_permutation_importance.py  06_make_figures.py
├── tests/      test_metrics.py  test_models.py  test_pipeline_integrity.py
├── results/    predictions/  tables/  logs/  models/  figure_captions.md
├── figures/    fig1.{pdf,png}  fig3.{pdf,png}  fig4.{pdf,png}  fig5.{pdf,png}
├── notebooks/  00_eda.ipynb  01_results_walkthrough.ipynb
└── paper/      slides/
```

Conventions:
- **Scripts compute, notebooks narrate.** `src/` + `scripts/` compute and write all artefacts; `notebooks/01_results_walkthrough.ipynb` only reads `results/` and `figures/`. Both notebooks execute cleanly via `run_all.sh`.
- **Single seed (`SEED = 42`) and parameters in `config.py`.**

---

## 11. Validation checks

- No target leakage; only `customerID` dropped; preprocessing inside `Pipeline`.
- Identical features and splits for both models; stratification keeps ~26.54% churn in train and test.
- Dummy baseline + default LR/XGB baselines reported alongside tuned models.
- Same log-loss objective and identical 5-fold tuning split for both models (no early-stopping asymmetry).
- Automated `pytest` suite covering metric math, simplified model/CV helpers, split integrity, OOF alignment, anti-leakage checks (scaler mean and OHE categories from train only, source-level guard on training files), sklearn metric cross-checks, and output/figure completeness.

---

## 12. Judgment calls the user must be able to defend or change

- **PR-AUC as primary metric** (alternative: ROC-AUC) — emphasises minority churner precision/recall.
- **Tuning on log-loss** — ensures well-calibrated probabilities needed for RQ2.
- **No SMOTE / class weights** — preserves true churn base rate and probability calibration.
- **10-fold CV (1 repeat) on train + 20% hold-out test** — every training row gets one clean OOF prediction, avoiding overlapping-repeat complexity.
- **Symmetric tuning (`learning_rate = 0.05`, no early stopping in CV)** — fair comparison with LR without an XGB-only early-stopping advantage.
- **Top-k% operating points (`10/20/30%`, `5–50%` sweep) + threshold 0.5 reference** — ties directly to fixed retention outreach budget while demonstrating why raw threshold 0.5 is unequal.
- **Out of scope on purpose:** nested CV, bootstrap CIs, McNemar, multi-seed robustness, recall-target thresholds, Optuna, cost-sensitive learning, SHAP, MCC/kappa/G-mean.

---

## 13. Paper (IEEE, ≤ 3,000 words) `[CHANGED 2026-12-07]`: status as submitted

Source in `paper/` (`main.tex` inputs `abstract`, `introduction`, `methods`, `results`, `discussion`, `appendix`, `references`); compiled with tectonic to `paper/build/main.pdf`, copied to `paper/main.pdf`. `bash scripts/audit.sh` must exit 0 before any commit (compile, `check_paper.py`, word count, number tracing, page renders).

- **Length:** 2,978 words of prose + captions (prose 2,643, captions 335); references and the appendix table are excluded. 7 pages.
- **Structure:** Abstract + keywords; I. Introduction (related work, RQ1, RQ2); II. Methodology (Data with Table I data profile, Models, Tuning, Evaluation); III. Results (A. Data Exploration with Fig. 1, B. RQ1 with Table II and Fig. 2, C. RQ2 with Table III and Fig. 3, D. Predictor importance with Fig. 4); IV. Discussion (Table IV strengths/weaknesses, Limitations); V. Conclusion; appendix Table V (hyperparameters).
- **Figures:** Fig. 1 = `fig1` (EDA), Fig. 2 = `fig3` (gains, PR, calibration, CV-vs-test dumbbell), Fig. 3 = `fig4` (threshold sweep, Δ recall vs budget, confusion matrices), Fig. 4 = `fig5` (permutation importance, tenure fit). No workflow/architecture figure (the concept diagram was dropped).
- **References (14):** all checked against DOI/publisher/Crossref pages; verification notes are comments at the top of `paper/references.tex`. cnsplots details come from the week-9 lecture (now verified, no longer `[UNVERIFIED]`). **Never invent citations.**
- **Limitations in the paper:** (1) class imbalance kept; (2) no nested CV, XGB chosen from a larger search; (3) trees near the upper bound, depth-2 within 0.001 tuning log-loss of depth 1; (4) one dataset, one 80/20 split, no formal significance test; (5) no contact-cost / customer-value model; (6) overlapping predictors in permutation importance; (7) 13 test rows duplicate a training row's predictors.
- **Open:** author name and email are `TODO` in `paper/main.tex` (the user fills them in).

---

## 14. Defence slides

Four blocks (10 min talk + 5 min Q&A): Problem and RQs (paper Fig. 1); Technique explained visually (LR vs XGBoost + threshold/confusion matrix worked example, drawn for the slides only); Key findings (paper Fig. 2–4); Conclusion and limits. Must explain plainly: boosting vs linear log-odds, why log-loss/Brier & PR-AUC over accuracy, why top-k% over threshold 0.5, why XGBoost gain is small here, and why LR's permutation drops look larger due to collinearity.

---

## 15. Timeline `[CHANGED 2026-12-07]` (deadline 7 Dec 2026)

| Date | Work |
|---|---|
| 21 Nov | Pipeline simplification & full verification [done] |
| 23 Nov | Widened search space, re-ran steps 02–06 [done] |
| 24–28 Nov | References verified (dates in `paper/references.tex` comments); first paper draft written, committed 7 Dec [done] |
| 7 Dec | `DATA_SOURCE.md` filled; EDA figure (08), gains + CV-vs-test panels; audit harness; three audit rounds (claims, figures, repo hygiene); full `run_all.sh` rerun reproduces all tables and PNGs [done] |
| 7 Dec | Author name/email in `paper/main.tex` (user); defence slides in `slides/` (separate session, numbers from `docs/key_numbers.md`); rehearse 10-min talk + 5-min Q&A [open] |

The hand-drawn Fig. 2 concept diagram planned for 22–23 Nov was dropped (no workflow/architecture figure in the paper).

---

## 16. Implementation log, step by step (status 2026-11-21)

Pipeline flow: `raw -> processed -> predictions -> tables -> figures`. All scripts (`01`–`06`), tests, figures (`1, 3, 4, 5`), captions, and walkthrough notebook are synchronised under the simplified Approach 2 design.

### Step overview

| Step | Script / notebook | Status | Key output |
|---|---|---|---|
| 00 EDA | `notebooks/00_eda.ipynb` | done, executed clean | 12-insight EDA |
| 01 Prepare data | `scripts/01_prepare_data.py` | done, current | `train.csv` (5,634), `test.csv` (1,409) |
| 02 Tune and train | `scripts/02_tune_and_train.py` | done, current | `results/models/*.joblib`, `tuning.json` |
| 03 Predict | `scripts/03_predict.py` | done, current | `oof_train.csv` (5,634), `test.csv` (1,409) |
| 04 RQ1 metrics | `scripts/04_rq1_metrics.py` | done, current | `table1*.csv`, `rq1_*.csv` |
| 05 RQ2 operating points | `scripts/05_rq2_operating_points.py` | done, current | `table2*.csv`, sweeps, `confusion_top20_test.csv`, `rq2_reading.csv` |
| 05b Explanation | `scripts/05b_permutation_importance.py` | done, current | `permutation_importance.csv`, `tenure_fit.csv` |
| 06 Figures | `scripts/06_make_figures.py` | done, current | [CHANGED 2026-12-07] `fig3, fig4, fig5` only (`.pdf` + `.png`); `fig1` now comes from `scripts/08_eda_figures.py` |
| Walkthrough | `notebooks/01_results_walkthrough.ipynb` | done, executed clean | Consolidated narrative notebook |

### Current verified numbers (seed 42, search space widened 2026-11-23)

- **Tuning (5-fold CV log-loss):**
  - `LR_tuned`: `C = 70.17`, CV log-loss = `0.41649` (flat plateau for `C` in ~10..1e4; default `C = 1` = `0.41672`).
  - `XGB_tuned`: `learning_rate = 0.05`, `n_estimators = 379`, `max_depth = 1`, `subsample = 0.848`, `colsample_bytree = 0.723`, `min_child_weight = 5`, `reg_lambda = 0.803`, CV log-loss = `0.41110`.
- **RQ1 (10-fold OOF mean ± SD; test in brackets):**
  - `PR-AUC`: LR `0.6635 ± 0.0325` (`0.6271`), XGB `0.6704 ± 0.0355` (`0.6670`), Δ = `+0.0068 ± 0.0118` (8/10 folds positive; test `+0.0399`). Dummy = `0.2654`.
  - `ROC-AUC`: LR `0.8462 ± 0.0159` (`0.8409`), XGB `0.8498 ± 0.0158` (`0.8461`), Δ = `+0.0036 ± 0.0060` (8/10; test `+0.0052`).
  - `Log-loss`: LR `0.4165 ± 0.0173` (`0.4218`), XGB `0.4117 ± 0.0165` (`0.4140`), Δ = `+0.0048 ± 0.0069` (8/10; test `+0.0078`).
  - `Brier`: LR `0.1349 ± 0.0066` (`0.1387`), XGB `0.1336 ± 0.0064` (`0.1354`), Δ = `+0.0013 ± 0.0027` (6/10; test `+0.0033`).
  - Test PR-AUC Δ is ~6x the OOF Δ; test has only 374 churners, so do not use it as the headline.
  - **Defaults:** `XGB_default` overfits (10-fold log-loss `0.4674` vs `LR_default` `0.4168`).
- **RQ2:**
  - Sweep `k = 5–50%`: XGB mean recall exceeds LR at 34/46 budgets (`73.9%`), LR at 11, tie at `k = 33` (mean rounded to 12 decimals; `[CHANGED 2026-12-07]` a float tie had been counted as negative), range `-0.0040` to `+0.0120`, 8 sign changes at `k = 9, 15, 16, 18, 22, 24, 37, 38` -> reading: **conditional** (sign-only rule, no noise threshold: treat as "differences within noise").
  - Test top 20%: LR `TP 186, FP 96, FN 188, TN 939`; XGB `TP 187, FP 95, FN 187, TN 940` (1 churner difference).
  - Threshold 0.5 (reference): LR flags `22.5%` (recall `0.5481`, precision `0.6467`) vs XGB `21.1%` (recall `0.5241`, precision `0.6599`).
- **Explanation (test set, n = 1,409):**
  - Permutation importance top 3: LR `InternetService 0.3136`, `tenure 0.2467`, `MonthlyCharges 0.1896`; XGB `tenure 0.1632`, `InternetService 0.0762`, `Contract 0.0701`. The "collinearity amplifies LR" reading is a hypothesis, not tested.
  - Tenure fit (`0–6`): observed `0.5563`, LR `0.4781`, XGB `0.5079`; (`7–12`): observed `0.3043`, LR `0.3914`, XGB `0.3492`.

---

## 17. Changelog vs original handoff

1. Test-set rule corrected (03 must read test features; Fig 5a needs test) — section 10.
2. Evaluation folds use fixed tree count, not early stopping on the fold — section 4.0.
3. Δ sign convention unified so positive = XGB better (flip for log-loss/Brier) — section 5.
4. Permutation importance on original columns, via pipelines on raw columns — sections 3, 8.
5. Encoder vs scaler leakage wording refined (only the scaler learns from data) — section 3.
6. Early-stopping optimism noted as asymmetric — superseded by item 21.
7. Table 2 gets OOF-based Δ alongside test Δ — section 6.
8. Recall-target thresholds — removed in item 21.
9. Tuning details merged — section 4.
10. Data claims verified on the real file — section 3.
11. Small `tests/` for `src/metrics.py` proposed — section 10.
12. Notebook layer added (`00_eda` + walkthrough) — section 10.
13. Search space history — kept `C` grid `1e-3..1e2` and `max_depth` `2–6`.
14. Code style simplified and `00_eda` expanded.
15. Notebook markdown convention kept concise.
16. Step 04 also reports threshold 0.5 (`table1b_threshold_0_5.csv`).
17. `scripts/05b_permutation_importance.py` separated from `06_make_figures.py`.
18. Leakage audit documented.
19. Config reset documented (2026-11-20).
20. Implementation log rewritten (2026-11-20).
21. **2026-11-21 (Approach 2 simplification for 10-min oral defence & 1-to-1 paper sync):**
    - Unified evaluation CV to **10-fold stratified × 1 repeat** (`5,634` OOF rows, no `repeat` column), eliminating repeat-0 vs pooled-OOF splits.
    - Made XGBoost tuning symmetric with LR (`XGB_LEARNING_RATE = 0.05`, `n_estimators` 50–400, no early stopping in CV, single search seed 42, removed search-stability duplicate loop).
    - Removed `give_reading()` / `"reading"` binary column from `04_rq1_metrics.py`, removed `recall-target` branch (`threshold_for_target_recall`, `TARGET_RECALLS`) from `src/metrics.py` and `05_rq2_operating_points.py`, removed `lr_odds_ratios.csv` from `05b` (and fixed `cfg.MODEL_DIR`), removed `fig3_test` and balanced Fig 4 row 2 confusion matrices in `06_make_figures.py`.
    - Removed Step 07 (`07_robustness_summary.py`, `run_robustness.sh`, multi-seed folders) and consolidated 8 intermediate notebooks into `notebooks/01_results_walkthrough.ipynb` (keeping `00_eda.ipynb`).
    - Added `tests/test_models.py`, updated `tests/test_metrics.py` and `tests/test_pipeline_integrity.py`, synced `results/figure_captions.md`, `run_all.sh`, and `README.md`.
22. **2026-11-23 (audit follow-up):** widened search space (LR `C` `1e-3..1e4` 27 values; XGB `max_depth` 1–6, `subsample` 0.5–1, `min_child_weight` 1–30, `reg_lambda` 0.1–100) because the best values sat on the old bounds; re-ran steps 02–06, all numbers, figures and captions refreshed. New findings recorded in 4.a/4.b: LR is effectively unregularised; winning XGB is depth-1 stumps; tuning asymmetry stated as limitation. Section 13 limitations updated.
23. **2026-12-07 (paper figures, audit, deadline 7 Dec 2026):**
    - New `scripts/08_eda_figures.py`: Fig. 1 (paper numbering) with panels a (churn by contract), b (by internet service), c (churn by 3-month tenure group, Wilson band), d (monthly-charge density, churned vs stayed); also writes the data profile table (`data_profile.csv`, Table I) and `eda_churn_by_category.csv`, `eda_churn_by_tenure.csv`, `eda_summary.csv`.
    - Fig. 2a (file `fig3`) is now a cumulative gains curve instead of ROC; Fig. 2d is a CV-vs-test dumbbell (fold mean ± 1 SD plus test-set gain). `05_rq2_operating_points.py` writes the new tables `gains_curve.csv`, `topk_sweep_oof_summary.csv`, `threshold_recall_gap_oof.csv`.
    - New `scripts/09_key_numbers.py` writes `docs/key_numbers.md` for the slides; audit harness `scripts/audit.sh` (compile, `paper/check_paper.py`, 3,000-word check, `paper/trace_numbers.py`, page renders).
    - XGBoost colour is now `#0072B2` and dashed (replaces `#56B4E9` in section 9).
    - Figure renumbering: paper Fig. 1–4 = files `fig1`, `fig3`, `fig4`, `fig5`; `06_make_figures.py` draws only `fig3`, `fig4`, `fig5`. The hand-drawn Fig. 2 concept diagram is dropped.
    - Correction to section 4.b: the best `max_depth = 1` sits on the lower search bound (the earlier statement that no best value sits on a bound was wrong).
    - Deadline: 7 Dec 2026; sections 1, 13 and 15 now state it. Section 13 rewritten from a plan into the submitted paper's status; section 15 rewritten as the actual timeline.
24. **2026-12-07 (audit round 4: claims, figures, repo):**
    - Paper: precision-recall curves described as crossing at low recall (LR higher at the very lowest recall); threshold range where XGB recall is higher stated as 0.74-0.80 (visible in Fig. 3a); no temporal wording for tenure; Table IV row "band favouring it"; LR log-loss flat only for C >= 1; top-k sweep stated as per fold; gains at 20% stated as pooled OOF; conclusion "one tuned setting instead of six"; SD spelled out; leaf penalty log scale.
    - Figures: grey dotted reference lines in Fig. 2b/2c, no-skill 0.265; Fig. 3b marks the one budget with band above zero; Fig. 3a y-label "Precision or recall"; Fig. 4a legend markers only; Fig. 1 churn axes in percent.
    - Repo: XGB bound test reads config.XGB_PARAM_SPACE (old 2-6 depth bounds were stale); all requirements pinned; figure numbering in code comments and HANDOFF sections 3-9 now uses paper numbers; docs/CLAUDE_CODE_HANDOFF.md marked as a historical snapshot.
