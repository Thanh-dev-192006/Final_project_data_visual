# HANDOFF — Telco Churn: Logistic Regression vs XGBoost (revised master context)

Living document. Imported by `CLAUDE.md`, so it is loaded in every session. Revised 2026-11-18 from the original handoff plus the tuning/regularisation addendum and a review pass; section 16 rewritten 2026-11-20 as a step-by-step implementation log.

Tags: **[CONFIRMED]** user decided · **[PROPOSED]** suggested, awaiting user · **[OPEN]** unknown · **[UNVERIFIED]** not checked · **[CHANGED]** differs from the original handoff (see changelog, section 17).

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

**Deadline: 30 Nov 2026.** Checkpoints: Proposal → Method and data → Preliminary results → Final. **[OPEN]** page limit, checkpoint dates, whether the proposal was approved with exactly these RQs, IEEE template (LaTeX vs Word).

Tool: **Python + cnsplots** (lecturer's library).

---

## 2. Topic, RQs, scope

- Customer churn prediction (binary), IBM Telco Customer Churn, **21-column version**. "Family C — Predictive ML": Logistic Regression (LR) and XGBoost.
- **RQ1:** How much does XGBoost improve over Logistic Regression in predicting churn?
- **RQ2:** Does that advantage hold when the decision threshold / operating point changes?
- Only RQ1 and RQ2. Already dropped: bootstrap-uncertainty clause, subgroup analysis.
- Contribution: a new empirical finding. Comparing two models is only meaningful at an operating point; one headline AUC can hide how the advantage varies with use.
- **Expectation [UNVERIFIED]:** LR and XGBoost often close on this dataset (AUC ~0.84–0.85 in public notebooks). "Small or no improvement" is a valid finding. Do not tune toward a desired result.

| Contribution | Method | Evidence |
|---|---|---|
| C1: how much XGB beats LR in discrimination and calibration (RQ1) | repeated CV + hold-out test; PR-AUC, ROC-AUC, log-loss, Brier | Fig 3, Table 1 |
| C2: how that advantage changes with operating point (RQ2) | threshold sweep; top-k%; recall-targeted thresholds | Fig 4, Table 2 |

---

## 3. Data and preprocessing

**Verified on the actual file (2026-11-18):** 7,043 rows × 21 cols; no duplicate rows or customerIDs; churn rate 26.54%; no NaN. `TotalCharges` has 11 blank strings, **all with tenure == 0 and all non-churners**.

- Drop `customerID`. Target `Churn` Yes/No → 1/0. `SeniorCitizen` already 0/1.
- **`TotalCharges` blanks [CONFIRMED: zero]:** set to 0 (no charges accrued yet) or drop the 11 rows (0.16%). Either is defensible; document it. Config: `TOTALCHARGES_BLANK_STRATEGY`.
- **"No internet service" / "No phone service" [CONFIRMED: collapse to "No"]:** `InternetService` / `PhoneService` already carry that information, so the separate level is redundant and perfectly collinear. Collapsing makes LR odds ratios cleaner. Counts: 1,526 no-internet rows, 682 no-phone rows.
- One-hot encode categoricals, **same feature set for both models**. Standardise numerics **for LR only**.
- **[CHANGED] Encoding/scaling placement:** build models as scikit-learn `Pipeline`s that take the *cleaned raw-column* DataFrame (`ColumnTransformer`: OneHotEncoder + StandardScaler for LR; OneHotEncoder only for XGB). Reasons: (a) the scaler learns statistics, so it must be fit on the training part of each fold; (b) one-hot encoding with a fixed category set learns nothing from data, so it is not a leakage source itself, but living in the pipeline keeps things simple; (c) permutation importance (section 8) needs to permute *original* columns.
- No leakage columns in this version. Still confirm nothing encodes post-churn information.
- **No SMOTE, resampling, `class_weight`, or `scale_pos_weight` [CONFIRMED]:** they distort predicted probabilities, which RQ2 depends on. Class imbalance is a stated limitation.

---

## 4. Experimental design

### 4.0 Splits and evaluation
- Stratified hold-out test **20%** (seed 42). Hyperparameters are frozen before the test set is used for anything.
- On train: **repeated stratified 5-fold × 3 repeats** (15 fold scores) → paired fold metrics and out-of-fold (OOF) predictions.
- **[CHANGED] Evaluation folds vs early stopping:** in the 15 evaluation folds, XGBoost uses the **fixed number of trees** from tuning (mean best iteration), *not* early stopping on the evaluation fold. Otherwise the evaluation fold would leak into model fitting and its score. Final refit on full train uses the same fixed tree count.
- No nested CV (scope). State in limitations: fold scores are slightly optimistic for both models because hyperparameters were tuned on the same train data.
- Save predictions: (a) OOF on train with `fold`, `repeat` ids, (b) test. Columns: true label + `LR`, `XGB` probabilities (cnsplots takes this directly).

### 4a. Regularisation (must be explainable in paper and defence)
- **LR: L2 only [CONFIRMED].** Objective = log-loss + penalty on coefficient size. sklearn knob `C` = inverse penalty strength (small C = strong). Standardise first (penalty is scale-sensitive). Needed because correlated features (`TotalCharges` ≈ tenure × `MonthlyCharges`; internet add-on groups) make coefficients unstable. L2 not L1/elastic net so all features stay and odds ratios stay readable. Caveat: coefficients are shrunk.
- **XGBoost [CONFIRMED]:** per tree `max_depth`, `min_child_weight`; per leaf `reg_lambda`; whole ensemble `learning_rate` × trees plus early stopping; randomness `subsample`, `colsample_bytree`. `gamma`, `reg_alpha` left at defaults. Defence line: "limit each tree, soften each leaf, learn slowly and stop early".
- Regularisation affects calibration (strong L2 → under-confident; many fast trees → over-confident). This is why tuning uses log-loss and why it links to RQ2.

### 4b. Tuning
- **Objective for both models: log-loss [CONFIRMED].** Both tuned; "equal effort" = each tuned to reasonable convergence, not equal trial counts.
- **Same CV folds for every config and both models**; pipeline refits scaler per fold [CONFIRMED].
- Tuning CV: stratified 5-fold × 1 repeat on train, mean log-loss.

| Model | Parameter | Range |
|---|---|---|
| LR | `C` | log grid 1e-3..1e2, 20 values (plain grid) |
| XGB | `max_depth` | 2–6 |
| XGB | `learning_rate` | 0.01–0.2 (log) |
| XGB | `subsample` | 0.6–1.0 |
| XGB | `colsample_bytree` | 0.5–1.0 |
| XGB | `min_child_weight` | 1–10 |
| XGB | `reg_lambda` | 0.1–10 (log) |
| XGB | trees | cap 2,000, chosen by early stopping |

- **[OPEN 2026-11-20] The ranges above are what `config.py` contains now; a widened space (C to 1e3, depth 1-6, changelog 13) was used in one earlier run. Decide which one is final (section 16).**
- **Random search, 40 configs [PROPOSED, user leaning yes]** for XGB. Why not Bayesian (Optuna) or Hyperband: simpler to explain; any gain likely within CV noise at ~7k rows and 6 parameters.
- Early stopping inside tuning uses each fold's validation part → tuning score slightly optimistic, **and the optimism applies to XGB only** (LR has no such step). State this asymmetry in limitations. Final tree count = mean best iteration across folds. **[UNVERIFIED]** the final fit sees ~25% more rows than a fold model, so the count may be slightly low; check the learning curve.
- **Search stability check [CONFIRMED]:** run the XGB search with two seeds (42, 123); best CV log-loss should be close.
- **Baseline rows in Table 1 [PROPOSED, yes]:** default LR (C=1) and default XGBoost next to tuned versions, to show how much of XGB's gain is tuning.
- Pitfalls: never tune on test; best-of-many selection is optimistic (winner's curse), hence the hold-out.
- Slide-only visuals (optional): LR validation curve over `C`; XGB learning curve with early-stopping point.

---

## 5. RQ1: how much does XGBoost improve over LR?

**[CHANGED] Sign convention.** Define **improvement of XGB over LR** so that positive always means XGB is better: for PR-AUC and ROC-AUC, Δ = XGB − LR; for log-loss and Brier, Δ = LR − XGB (lower is better). State this in Table 1 and Fig 3d, or readers will misread signs.

Compute Δ on the test set and per CV fold (paired, same folds).

**Table 1 (threshold-free):** PR-AUC (primary; naive baseline = prevalence ≈ 0.265), ROC-AUC, log-loss, Brier. Mean ± SD over the 15 folds, plus test value. Rows: dummy baseline, default LR, default XGB, tuned LR, tuned XGB. Absolute and relative Δ. Optional: DeLong p-value for AUC difference in the caption (skip if short of time).

**Fig 3:** (a) ROC overlay, (b) PR overlay, (c) calibration curves with Brier in legend, (d) dot plot of per-fold Δ.

**Reading rule (fixed before looking at results):** Δ is "clear" if positive in most folds **and** mean Δ exceeds the SD of Δ across folds; otherwise "within noise". No t-test across folds (folds not independent).

---

## 6. RQ2: does the advantage hold when the operating point changes?

Do not compare at the same raw threshold. Use equivalent operating points:
1. **Same budget (top-k%):** contact the top k% by predicted risk; k ∈ {10, 20, 30} for the table, sweep 5%–50% for the curve. Report recall, precision, lift. Rank-based, calibration-independent.
2. **Same target recall (60/70/80%):** pick each model's threshold on **OOF train predictions** (pool all 3 repeats) to hit the target, apply to test, report *achieved* recall and precision. **[UNVERIFIED]** OOF models are fold models while test uses the full-train refit, so calibration differs slightly; achieved recall on test may deviate from target. That deviation is reported, not hidden.
3. **Threshold 0.5:** reference only.

**Fig 4:** (a) precision/recall/F1 vs threshold; (b) Δ recall vs k% with band from per-fold OOF Δ (rank *within* each fold, k% of that fold); (c) confusion matrices at **top 20%, fixed in advance**, k stated in caption.

**[CHANGED] Table 2 uncertainty:** the test set has only ~1,409 rows (~370 churners), so Δ at a single k is noisy. Add a Δ column computed from OOF folds (mean ± SD) next to the test value, or state in the caption that small test Δ is not conclusive.

**Reading rule:** advantage "holds" if Δ > 0 across the range; "conditional" if it changes sign or concentrates in one region.

---

## 7. Metrics

Confusion matrix here: TP = churner flagged; FP = flagged unnecessarily (contact cost); FN = missed churner; TN = correctly left alone.

- **Table 1:** threshold-free (section 5). **Table 2:** per operating point (top-10/20/30%, recall-target 60/70/80%, threshold 0.5), per model: precision, recall, F1, specificity, accuracy (reference only; "no churn for all" ≈ 73.5%).
- Deliberately not added: MCC, kappa, G-mean, balanced accuracy.

---

## 8. Explanation / understanding

- Confusion matrix: Fig 4c plus worked example in Fig 2.
- **Permutation importance on the test set for both models**, drop in PR-AUC, repeated several times (e.g. 10) and averaged.
  - **[CHANGED]** permute the **original columns** (a categorical feature as one unit), not individual one-hot dummies. This is why models are pipelines on raw columns.
  - Do not compare XGB gain importance with LR coefficients.
- Direction: LR odds ratios (exp coef) and the churn-by-tenure curve.
- Question: do both models rely on the same drivers (contract, tenure, internet service)? If yes, any XGB gain likely comes from non-linearity/interactions, not new information.
- Caveats: correlated features share importance; importance ≠ causation. SHAP out of scope.

---

## 9. Figures (cnsplots)

Python **3.12** (verified: `python` = 3.12.9 on this machine; cnsplots install failed on 3.13 in the lecturer's test). `pip install -r requirements.txt`; **pin `cnsplots==0.8.0`** **[UNVERIFIED]** that this version installs and is what the lecture used. Docs: cnsplots.farid.one, github.com/faridrashidi/cnsplots. **[UNVERIFIED]** `cnsplots skill install --agent claude --scope project`. **Function arguments are unverified; check the docs or run a smoke test before relying on them.**

Workflow: `cns.settings` → `cns.figure(w, h, color_cycle="OkabeIto", unit="mm")` or `cns.multipanel(max_width=..., unit="mm")` → `cns.<plot>(data=df, ...)` → `cns.savefig("figures/figN.pdf")`. Catalogue: barplot, boxplot, violinplot, stripplot, histplot, kdeplot, scatterplot, regplot, lineplot, heatmapplot, rocplot, precisionrecallplot, calibrationplot, confusionplot, forestplot, figure, multipanel, placeholderplot, savefig.

**Standards (lecture wk 9):** 89 mm (1 col) or 183 mm (2 col), check IEEE template; Arial/Helvetica 5–7 pt; vector PDF for paper, PNG for slides; Okabe–Ito palette, no red–green, no rainbow; panel labels a, b, c; draw at final size; axis label = variable + unit; bars start at 0; shared axes for compared panels; show and name uncertainty; legends never cover data; captions stand alone with the finding first; **p-values in captions, not in plots**; one object = one colour across the paper.

| Fig | Content | Tool |
|---|---|---|
| 1 | Data and problem: churn by contract, internet service, payment method; tenure distribution | cnsplots |
| 2 | **Technique explanation**: LR (linear sum → log-odds → sigmoid) vs XGBoost (additive trees) + worked threshold example with small confusion matrix | draw.io / Inkscape / TikZ (not cnsplots) |
| 3 | RQ1: ROC, PR, calibration, per-fold Δ | cnsplots |
| 4 | RQ2: metrics vs threshold, Δ recall vs k%, confusion matrices at top 20% | cnsplots |
| 5 | (a) permutation importance; (b) churn vs tenure with LR/XGB fits | cnsplots |

**Cut order if behind:** DeLong → Fig 5(b) → Fig 5(a). **Never cut Fig 2** or the confusion matrix.

---

## 10. Repository structure

```
Final_project_data_visual/          (repo root)
├── HANDOFF.md, CLAUDE.md, README.md, requirements.txt, config.py, run_all.sh
├── data/raw/ (CSV + DATA_SOURCE.md)   data/processed/   (seed_<n>/ for robustness runs)
├── src/        preprocess.py  models.py  metrics.py   (shared functions, no run logic)
├── scripts/    01_prepare_data  02_tune_and_train  03_predict  04_rq1_metrics
│               05_rq2_operating_points  05b_permutation_importance  06_make_figures
│               07_robustness_summary  run_robustness.sh
├── tests/      test_metrics.py  test_pipeline_integrity.py
├── results/    predictions/  tables/  logs/  models/  (seed_<n>/ for robustness runs)  figure_captions.md
├── figures/    fig1 fig3 fig3_test fig4 fig5 (+ src_diagrams/)      paper/      slides/
├── notebooks/  00_eda  01_prepare_data  02_tuning  03_predict  04_rq1_metrics
│               05_rq2_operating_points  05b_explain  06_figures  07_robustness (built, not run)
```

Conventions:
- **[CHANGED] Scripts compute, notebooks narrate.** `src/` + `scripts/` are the only source of results (no hidden state). Notebooks, one per step (`00_eda`, `01_prepare_data`, `02_tuning`, later `03_predict`, `04_rq1`, `05_rq2`, `06_figures`), only *read* `results/` and explain/check it, and are re-executed top-to-bottom by `run_all.sh` (`jupyter nbconvert --execute`). Every number/figure in the paper still comes from a script. Kernel: `telco-churn` (venv). `00_eda` is the exploration step (no script): data quality, target balance, leakage check, churn by feature, collinearity; pattern-finding uses the train split only. Paper Fig 1 is still generated by `scripts/06`.
- Flow: `raw → processed → predictions → tables/figures`; every paper number traces to a file in `results/`.
**[CHANGED] Code style (user request 2026-11-18).** Simple, explicit, readable by the user and the examiner:
one small function = one job; no function that mixes several steps or returns many things; scripts are linear
top-to-bottom with numbered comment blocks; modules `src/*` import `config as cfg` instead of long argument lists;
settings written out by name (no `**params`); short docstrings in plain English; blank lines between steps. Libraries
and algorithms are unchanged. After a style refactor, re-run and confirm results are identical (done for 01 and 02:
train/test CSV hashes and all tuning scores matched exactly).
- Seeds and parameters only in `config.py`. Log library versions and best hyperparameters to `results/logs/`.
- **[CHANGED] Test-set rule:** original said "test read only in scripts 04 and 05", but `03_predict` must read test features to produce test predictions, and Fig 5a needs test data. Corrected rule: **the test set is not touched in scripts 01–02 (tuning and fitting); test *labels* are used only after hyperparameters are frozen (03 onward).** Permutation importance (Fig 5a) runs in `06_make_figures.py` or a dedicated script, loading saved models.
- Suggested: a small `tests/` for `src/metrics.py` only (top-k recall, recall-target threshold, Δ sign convention). These are error-prone and feed graded numbers. **[PROPOSED]**

---

## 11. Validation checks

- No target leakage; only `customerID` dropped.
- Identical features and splits for both models; stratification keeps ~26.5% churn in each split.
- Dummy baseline reported.
- Same objective, same folds, comparable tuning effort.
- **Robustness over 3 seeds (42, 123, 2026):** the seed changes the hold-out split, CV folds, and search. Do conclusions change? Note runtime (XGB search × 3).
- Search-stability check (two search seeds).
- LR coefficient sign sanity (longer tenure → lower odds; month-to-month → higher).
- Calibration curve for both models.

---

## 12. Judgment calls the user must be able to defend or change

- PR-AUC as primary metric (alternative: ROC-AUC).
- Tuning on log-loss.
- The "Δ is clear" reading rule (fixed before results).
- Top-k% ignores real contact cost and customer value (no expected-profit curve by design).
- No nested CV.
- `TotalCharges` blank handling; collapsing "No internet/phone service".
- Default-hyperparameter baseline rows; 40 XGB configs.
- Out of scope on purpose: bootstrap CIs, McNemar, extra models, SMOTE/class weights, Optuna, cost-sensitive learning, subgroups, SHAP, MCC/kappa/G-mean.

---

## 13. Paper plan (IEEE, ≤ 3,000 words)

| Section | Words |
|---|---|
| Abstract + keywords | 150 |
| Intro + Related Work + RQs | 500 |
| Methodology (incl. Fig 2) | 800 |
| Results (claim → evidence → reference, no interpretation) | 800 |
| Discussion + Conclusion + limitations | 600 |

Writing order: Methods → Results → Discussion → Intro/Related → Conclusion → Abstract/Title. Discussion: finding → why → prior work → limitation → implication.

Related work needs real sources (DOIs) on: telecom churn prediction; LR vs gradient boosting on Telco; threshold/operating-point evaluation; calibration. **Never invent citations.** Cite dataset and software (scikit-learn, XGBoost, **Rashidi, F. (2026). cnsplots** **[UNVERIFIED]** details).

Limitations to include: class imbalance, no nested CV (optimistic fold scores), early-stopping asymmetry (favours XGB), single dataset, one split for test, no cost model, correlated features in importance.

---

## 14. Defence slides

Four blocks: Problem and RQs; Technique explained visually (Fig 2, confusion matrix, calibration idea); Key findings (Figs 3–5); Conclusion and limits. The user must explain from scratch: boosting, log-loss/Brier/calibration, why same-threshold comparison misleads, what permutation importance does, why L2 / why early stopping.

---

## 15. Timeline (written 2026-11-18; progress is ahead of plan, see section 16)

| Date | Work |
|---|---|
| 18–19 Nov | Scaffold [done]; scripts 01–03 |
| 20–21 | RQ1 metrics + Fig 3 |
| 22–23 | RQ2 + Fig 4 |
| 24 | Fig 1, 2, 5 |
| 25–28 | Paper |
| 29 | Slides, README, requirements |
| 30 | Buffer, final check |

One buffer day only. Ask the user for checkpoint dates and reorder if needed.

---

## 16. Implementation log, step by step (status 2026-11-20)

Pipeline flow: `raw -> processed -> predictions -> tables -> figures`. Scripts compute, notebooks narrate. Every number below was read from the files in `results/` on 2026-11-20 unless marked **[from agent report]** (not re-checked by the orchestrator).

**Read this first: stale artefacts [OPEN decision]**
- `config.py` currently has the ORIGINAL search space (LR `C` grid 1e-3..1e2, 20 values; XGB `max_depth` 2-6). The widened space from changelog item 13 (C to 1e3, depth 1-6) is no longer in `config.py`. Nobody in this session changed it on purpose; the user may have. **Decision needed: keep the current space or restore the widened one** (the previous run with the widened space chose C=56.2 and XGB depth=1).
- While preparing the 3-seed run, steps 01-05 were re-run in default mode under the current config. So `data/processed/`, `results/models/`, `results/logs/tuning.json`, `results/predictions/` and all tables of steps 03-05 are NEW and consistent with each other. The old copies were overwritten.
- NOT regenerated, therefore stale (old models and old numbers): `results/tables/permutation_importance.csv`, `tenure_fit.csv`, `lr_odds_ratios.csv`, all figures `figures/fig*`, `results/figure_captions.md`, and the executed outputs of notebooks 02-06. Re-run 05b, 06 and the notebooks after the config decision, before quoting any number in the paper.

### Step overview

| Step | Script / notebook | Status | Key output |
|---|---|---|---|
| 00 EDA | `notebooks/00_eda` (no script) | done; chart review by user pending | 12-insight table |
| 01 Prepare data | `scripts/01_prepare_data.py`, nb 01 | done, current | `data/processed/train.csv`, `test.csv` |
| 02 Tune and train | `scripts/02_tune_and_train.py`, nb 02 | done, current (re-run 2026-11-19) | `results/models/*.joblib`, `results/logs/tuning.json` |
| 03 Predict | `scripts/03_predict.py`, nb 03 | done, current | `results/predictions/oof_train.csv`, `test.csv` |
| 04 RQ1 metrics | `scripts/04_rq1_metrics.py`, nb 04 | done, current | `table1*.csv`, `rq1_*.csv` |
| 05 RQ2 operating points | `scripts/05_rq2_operating_points.py`, nb 05 | done, current | `table2_*.csv`, sweeps, `rq2_reading.csv` |
| 05b Explanation | `scripts/05b_permutation_importance.py`, nb 05b | written and run once; **stale** | permutation importance, tenure fit, odds ratios |
| 06 Figures | `scripts/06_make_figures.py`, nb 06 | written and run once; **stale** | `figures/fig1,3,3_test,4,5` |
| 07 Robustness (3 seeds) | `scripts/run_robustness.sh`, `07_robustness_summary.py`, nb 07 | written, **not run** | `robustness_summary.csv` (planned) |
| Tests | `tests/` | 66 pass (orchestrator re-ran) | metric unit tests + pipeline integrity |

### Step 00 - EDA (`notebooks/00_eda.ipynb`)
- **Purpose:** understand the data before modelling; find what the later steps must handle.
- **Done:** 8 sections A-H: data quality, target balance, leakage check, churn rate by feature, tenure and charges curves, Cramer's V ranking, Contract x tenure and InternetService x Contract interactions, add-on counts, collinearity; closing table of 12 insights. Pattern-finding uses the train split only.
- **Findings used later:** churn 26.5% (a "nobody churns" rule is 73.5% accurate, so accuracy is a weak metric); 11 blank `TotalCharges` rows all have tenure 0; corr(`TotalCharges`, tenure x `MonthlyCharges`) = 0.9996 (why LR needs L2); Contract, InternetService and PaymentMethod show the largest churn-rate gaps; `gender` is nearly irrelevant.
- **Open:** the user has not yet reviewed the charts; markdown is longer than the "short notebook" convention.

### Step 01 - Prepare data (`src/preprocess.py`, `scripts/01_prepare_data.py`)
- **Purpose:** clean the raw CSV once and make the hold-out split.
- **Done (one function = one job):** `load_raw`; `drop_id_column`; `encode_target` (Yes/No -> 1/0); `fix_total_charges` (strip, blank -> NaN, to numeric, fill 0.0); `merge_no_service_levels` ("No internet service"/"No phone service" -> "No"); `clean`; `split` (stratified 20%, seed from `config`).
- **Result:** 7,043 rows -> train 5,634 / test 1,409; 20 columns (19 features + target); churn 26.54% in both; no NaN; 8 train rows with `TotalCharges` = 0 (equal to the tenure-0 rows).
- **Checks:** asserts in the script; integrity tests (sizes, churn gap < 0.5 pp, same columns, no ID column).
- **Decisions:** zero-fill and "No" collapse are CONFIRMED (section 3). Bug found while refactoring: `replace("", None)` behaves differently in pandas 2.x and 3.x; changed to `np.nan`, output hashes identical.
- **Leakage:** every transformation before the split is a constant or a per-row rule; nothing is learned from data.

### Step 02 - Tune and train (`src/models.py`, `scripts/02_tune_and_train.py`)
- **Purpose:** choose hyperparameters on TRAIN only, then fit the final models.
- **Done:** two sklearn Pipelines on raw columns (`ColumnTransformer`: one-hot for both, `StandardScaler` for LR only); `make_folds` creates the folds once and shares them across every config and both models; LR grid over `C` (`tune_lr`); XGBoost random search written as an explicit loop of 40 configs (`draw_xgb_params`, `score_xgb_config`, `tune_xgb`) with early stopping on each fold's validation part; the search is repeated with a second seed as a stability check. Final fit on all train rows for four models: LR tuned, XGB tuned, LR default (C=1), XGB default (library defaults, 100 trees).
- **Result (current run, seed 42):** LR best C = 54.56, CV log-loss 0.4165; XGB best CV log-loss 0.4100 with `max_depth` 2, `learning_rate` 0.070, `subsample` 0.634, `colsample_bytree` 0.708, `min_child_weight` 6, `reg_lambda` 0.121, 145 trees; stability gap between the two search seeds 0.00008.
- **Decisions:** Random Search is our own loop, not `RandomizedSearchCV` (early stopping per fold is awkward there, and the loop is easy to explain). Early stopping inside tuning makes the XGB tuning score slightly optimistic and LR has no equivalent: asymmetry to state in limitations.
- **Not touched:** test data (source guard test confirms `test.csv`, `X_test`, `y_test` do not appear in `02` or `src/models.py`).
- **Search-space history [OPEN]:** run 1 (original space) chose C=54.6 and depth 2, both at a range edge; run 2 (widened space) chose C=56.2 and depth 1; the current `config.py` is back to the original space (see top of this section).

### Step 03 - Predict (`scripts/03_predict.py`)
- **Purpose:** save predictions once so that every later step only reads files.
- **Done:** (a) out-of-fold predictions on train for 5 folds x 3 repeats = 15 folds, refitting fresh models per fold with the frozen hyperparameters (XGB uses the fixed tree count from tuning, no early stopping); (b) test predictions from the final models saved in step 02 (loaded with `joblib`, not refitted).
- **Output:** `oof_train.csv` 16,902 rows (5,634 x 3), columns `row, repeat, fold, y_true, LR, XGB, LR_default, XGB_default`; `test.csv` 1,409 rows.
- **Checks:** every train row appears once per repeat; 15 folds; probabilities in [0,1]; no NaN; saved models reproduce the saved test predictions (`allclose`).
- **Known limit:** repeat 0 of these folds IS the set of tuning folds (same seed, verified), and the XGB tree count came from the same rows; repeats 1-2 are new partitions. No nested CV, so fold scores are slightly optimistic (docstring updated).
- **Notebook 03:** shows the files, sanity checks, a first look at scores, and ROC/PR curves (matplotlib, exploration only). Its metric cells overlap with step 04; planned: keep only checks and plots there.

### Step 04 - RQ1 metrics (`src/metrics.py`, `scripts/04_rq1_metrics.py`)
- **Purpose:** answer RQ1: how much does XGBoost improve over LR?
- **Done:** `src/metrics.py` holds small pure functions: `pr_auc`, `roc_auc`, `log_loss`, `brier`, `confusion_counts`, `accuracy`, `precision`, `recall`, `f1`, `specificity`, `flag_by_threshold`, `flag_top_k`, `topk_*`, `threshold_for_target_recall`, and `improvement` (sign convention: positive = XGB better; log-loss and Brier flipped). Division by zero is defined as 0.0. The script scores each of the 15 folds on its own validation rows, then reports mean and SD (ddof 1) and the test value; rows are dummy, LR/XGB default, LR/XGB tuned. Added at the user's request: accuracy, precision, recall, F1 at threshold 0.5 (`table1b_threshold_0_5.csv`).
- **Output:** `table1_threshold_free.csv`, `table1b_threshold_0_5.csv`, `rq1_fold_deltas.csv`, `rq1_delta_summary.csv`.
- **Result (tuned pair, fold mean +- SD; test in brackets):**

| Metric | LR | XGB | Mean delta | Folds positive | Reading |
|---|---|---|---|---|---|
| PR-AUC | 0.660 +- 0.017 (0.627) | 0.670 +- 0.019 (0.667) | +0.0101 | 12/15 | clear (mean 0.0101 > SD 0.0096, barely) |
| ROC-AUC | 0.846 (0.841) | 0.850 (0.849) | +0.0041 | 13/15 | within noise (mean = SD) |
| Log-loss | 0.417 (0.422) | 0.411 (0.412) | +0.0059 | 13/15 | clear |
| Brier | 0.135 (0.139) | 0.133 (0.134) | +0.0017 | 13/15 | within noise |

  At threshold 0.5 all four threshold metrics are within noise; XGB has higher precision (+0.013) and lower recall (-0.016). Dummy PR-AUC = 0.265 = prevalence. XGB default is clearly worse than XGB tuned (log-loss 0.477 vs 0.411) while LR default is about equal to LR tuned, so much of XGB's apparent gain over a default LR is tuning.
- **Reading rule (fixed in advance):** "clear" if positive in more than half of the folds AND mean delta > SD of delta; otherwise "within noise". Two readings flip between "clear" and "within noise" on tiny margins, so report them as borderline, not as findings. The rule has no "worse" label, so the default pair (XGB worse) is also labelled "within noise" (open: add a label).
- **Test deltas** are much larger than CV deltas (PR-AUC +0.040) because the test set has about 370 churners; they are not the main evidence.

### Step 05 - RQ2 operating points (`scripts/05_rq2_operating_points.py`)
- **Purpose:** answer RQ2: does the advantage hold when the operating point changes?
- **Done (tuned LR and XGB):** top-k% for k = 10, 20, 30 and a sweep 5-50%; recall-target thresholds 60/70/80% **chosen on pooled OOF only** and applied to test; threshold 0.5 as reference. Table 2 per model: precision, recall, F1, specificity, accuracy, lift. OOF-based delta (mean +- SD over 15 folds, ranking within each fold) next to the test delta for top-k and 0.5; recall-target rows have a test delta only. Threshold sweep on pooled OOF, confusion counts at top 20% on test, and an RQ2 reading.
- **Output:** `table2_operating_points.csv`, `table2_delta.csv`, `topk_sweep_oof_folds.csv`, `topk_sweep_test.csv`, `threshold_sweep.csv`, `confusion_top20_test.csv`, `rq2_reading.csv`.
- **Result:** reading = **conditional**: mean recall improvement (XGB - LR) is positive for 36 of 46 k values (78.3%), range -0.006 to +0.011, sign changes at k = 10, 17, 18, 19, 36, 38. Test, top 20%: LR recall 0.497 / precision 0.660, XGB 0.516 / 0.684; confusion LR tp 186, fp 96, fn 188, tn 939; XGB tp 193, fp 89, fn 181, tn 946. Recall-target rows on test land within +-0.022 of the target (reported, not hidden).
- **Decisions:** the target-recall threshold is the need-th highest churner probability with need = ceil(target x churners) (ties can give recall above target); `ceil(k x n)` is computed after rounding to 9 digits so 0.1 x 10 does not give 2 flagged customers instead of 1.
- **Caveat:** the advantage is small and not consistent across k; OOF fold SD is larger than the mean delta at most k.

### Step 05b - Explanation (`scripts/05b_permutation_importance.py`) - STALE
- **Purpose:** which features drive each model, and do both rely on the same ones?
- **Done:** permutation importance on TEST for both models, drop in PR-AUC, 10 repeats, original columns permuted as units (own loop, `X_test` is not mutated); churn vs tenure bins (observed vs LR vs XGB); LR odds ratios (numeric columns per 1 SD; correlated features; not causal).
- **State:** outputs were produced from the earlier models (before the re-run) **[from agent report]**; re-run after the config decision.

### Step 06 - Figures (`scripts/06_make_figures.py`) - STALE numbers
- **Purpose:** paper and slide figures with `cnsplots` (Okabe-Ito, Arial, 183 mm wide, PDF + PNG). The script only reads files; it fits nothing.
- **Done:** Fig 1 (data and problem, train only), Fig 3 (ROC, PR, calibration, per-fold delta; OOF repeat 0) plus `fig3_test` (same on test), Fig 4 (metrics vs threshold, recall improvement vs k with +-1 SD band, confusion matrices at top 20%), Fig 5 (permutation importance, churn vs tenure); caption drafts in `results/figure_captions.md`. Fig 2 (technique explanation) is hand-drawn and not generated.
- **Verified:** `fig3` and `fig4` viewed by the orchestrator (clean, legends clear of data; known cosmetic issues: empty right half in Fig 4 row 2, legends say "LR"/"XGB" in cnsplots panels). `fig1` and `fig5` taken from the agent report only.
- **Pitfalls found by the cnsplots smoke test:** `multipanel` does not inherit `color_cycle` (set `cns.settings.palette_qual`); legends can cover data in small panels.
- **State:** rendered from the older tables; re-render after the config decision.

### Step 07 - Robustness over 3 seeds (written, not run)
- **Purpose:** do conclusions change with seeds 42, 123, 2026 (split, folds, search seed)?
- **Done:** `config.py` reads `CHURN_SEED` (default 42); for other seeds outputs go to `results/seed_<n>/` and `data/processed/seed_<n>/`; `MODEL_DIR` added to `config.py` and used by `02` and `03`; `SEARCH_STABILITY_SEEDS = [SEED, 123 or 42]`; `scripts/run_robustness.sh` (steps 01-05 for seeds 123 and 2026), `scripts/07_robustness_summary.py`, `notebooks/07_robustness.ipynb` (built, not executed). The default run's behaviour is unchanged by these edits (verified by re-running the original `config.py`/`02`/`03` in a copy: identical files).
- **Open:** run after the config decision; add 07 to `run_all.sh` carefully (its globs would otherwise run `07_robustness_summary.py` before the seed folders exist).

### Cross-cutting work
- **Tests (66 pass, re-run 2026-11-20):** 21 metric unit tests (top-k and ties, target-recall threshold, sign convention, zero denominators) and 45 integrity tests (split, folds and OOF labels, saved-model predictions, scaler/encoder fitted on train only, source guards, metric cross-check against plain sklearn).
- **Leakage and logic audit (code read + tests):** no statistic learned before the split; scaler and encoder inside pipelines; test not read in steps 01-02; thresholds chosen on OOF only; fold labels match sklearn's split order. Known limits: repeat-0 folds equal the tuning folds and the tree count came from the same rows (no nested CV); 13 of 1,409 test rows have feature values identical to a train row (7 with the same label), 26 duplicates inside train.
- **`run_all.sh`:** pytest, then `scripts/0*.py` in byte order (01, ..., 05_rq2, 05b, 06), then notebooks 00..06 with `nbconvert`. Not yet run end to end (it repeats tuning, about 1-2 min).
- **Code style:** one small function = one job, linear scripts, settings by name; notebooks use short markdown and only read `results/`.
- **Environment:** `.venv` Python 3.12.9, `cnsplots==0.8.0`, scikit-learn 1.9.1, xgboost 3.4.1; kernel `telco-churn`.

### Next tasks
1. **Decide the search space** (current vs widened), then re-run 01-05, 05b, 06, notebooks 02-06 and refresh captions.
2. Run the 3-seed robustness (07) and write the conclusion table.
3. User review of EDA charts; review `fig1`/`fig5` by eye.
4. Paper (section 13) and slides (section 14); hand-draw Fig 2; fill `DATA_SOURCE.md` (URL, licence); run `run_all.sh` end to end; README.

---

## 17. Changelog vs original handoff

1. Test-set rule corrected (03 must read test features; Fig 5a needs test) — section 10.
2. Evaluation folds use fixed tree count, not early stopping on the fold — section 4.0.
3. Δ sign convention unified so positive = XGB better (flip for log-loss/Brier) — section 5.
4. Permutation importance on original columns, via pipelines on raw columns — sections 3, 8.
5. Encoder vs scaler leakage wording refined (only the scaler learns from data) — section 3.
6. Early-stopping optimism is asymmetric (XGB only) — sections 4b, 13.
7. Table 2 gets OOF-based Δ to show uncertainty (small test set) — section 6.
8. Recall-target thresholds: OOF vs refit calibration mismatch flagged — section 6.
9. Tuning details from addendum merged (5×1 tuning CV, ranges, 40 configs, baseline rows, search-stability check) — section 4.
10. Data claims verified on the real file (counts, blanks all tenure 0, all non-churn) — section 3.
11. Small `tests/` for `src/metrics.py` proposed — section 10.
12. Notebook layer added (scripts compute, notebooks narrate), one notebook per step including a new `00_eda` (the original plan had no EDA step; only Fig 1) — section 10.
13. Search space widened after run 1 hit edges: LR C grid to 1e3 (25 values), XGB `max_depth` 1–6. Run 2: LR best C=56 (interior, flat curve); XGB best depth=1 (new edge; stumps = additive model), CV log-loss 0.4099 vs LR 0.4165, stability gap 0.0005 — section 4b.
14. Code style simplified (section 10) and `00_eda` expanded to sections A-H with 12 insights table (Cramer's V ranking, tenure/MonthlyCharges curves, contract x tenure and internet x contract heatmaps, add-on counts, collinearity).
15. Notebook convention: markdown cells short and focused on the main point; notebooks 01 and 02 rewritten in the simple code style (section 10).
16. Step 04 also reports accuracy, precision, recall, F1 at threshold 0.5 (user request, `table1b_threshold_0_5.csv`); MCC/kappa/G-mean/balanced accuracy still out of scope.
17. `scripts/05b_permutation_importance.py` added (permutation importance, tenure fit, LR odds ratios) so `06_make_figures.py` only reads and draws.
18. Leakage audit documented: repeat-0 folds = tuning folds; 13 train/test feature duplicates (section 16).
19. 2026-11-20: `config.py` was found back at the original search space (not the widened one of item 13); steps 01-05 were re-run under it and the old outputs overwritten. Open decision and list of stale artefacts in section 16.
20. Section 16 rewritten as a per-step implementation log (purpose, what was done, outputs, results, decisions, limits, status); repo tree in section 10 updated; step 07 (3-seed robustness) added as written but not run.
