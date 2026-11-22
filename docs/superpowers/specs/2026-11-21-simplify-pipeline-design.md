# Pipeline Simplification Design (Approach 2)

**Date:** 2026-11-21
**Project:** Telco Churn — Logistic Regression vs XGBoost (*Research Through Data Visualisation*, FDA, NEU)
**Status:** Approved by user

---

## 1. Intent & Why
Remove over-engineered experimental layers so that **production code ↔ tables & figures ↔ research paper (≤ 3,000 words) ↔ 10-minute oral defence** match **1-to-1**, and every methodological decision can be explained plainly to an examiner seeing the problem for the first time.

## 2. Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Single seed (`SEED = 42`), single evaluation CV scheme (**10-fold Stratified CV × 1 repeat**) so each training customer has exactly one out-of-fold (OOF) prediction.
  - Symmetric tuning between Logistic Regression (L2 grid) and XGBoost (random search with fixed `learning_rate = 0.05` and explicit `n_estimators`, removing per-fold early stopping and duplicate search stability runs).
  - Honest RQ1 reporting (`mean ± SD`, folds positive, per-fold dot plot) without the brittle `"clear"` / `"within noise"` binary label.
  - Focused RQ2 operating-point evaluation using **top-k% (same budget)** and **threshold 0.5 (reference)** without the `recall-target` branch.
  - Consolidated notebooks (`00_eda.ipynb` + `01_results_walkthrough.ipynb`), synced figures (`fig1`, `fig3`, `fig4`, `fig5`), synced captions, and updated tests/docs.
- **Non-Goals:**
  - Changing the dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`), adding new model families, or introducing SMOTE / class weights.
  - Writing the final IEEE paper, building defence slides, or drawing Fig 2 during this code refactoring task.
- **Anti-Goals:**
  - Leaving stale numbers in figures, captions, or `HANDOFF.md`.
  - Modifying or deleting code before capturing a clean Git snapshot on `main`.

## 3. Constraints
- Python 3.12.9 (`.venv`), `cnsplots==0.8.0`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `pytest`.
- Maintain strict anti-leakage guarantees: `test.csv` untouched during tuning/fitting; `StandardScaler` and `OneHotEncoder` fit inside `sklearn.pipeline.Pipeline`.
- Maintain publication-ready figure standards: 183 mm two-column layout, Arial/Helvetica 6–7 pt, Okabe–Ito palette, vector PDF + PNG outputs.

## 4. Approaches Considered
1. **Approach 1 (Trim edges, keep 5×3 CV):** Removes Step 07 and `recall-target`, but keeps 3-repeat CV (`repeat 0` vs `15 folds` vs `pooled OOF`), which remains confusing in a 10-minute defence.
2. **Approach 2 (CHOSEN — Full simplification for 10-min defence):** Combines edge trimming with `10-fold × 1 repeat` OOF and symmetric XGBoost tuning (`learning_rate = 0.05`, no early stopping inside CV), creating a single unified OOF source and 1-to-1 code-to-paper alignment.
3. **Approach 3 (Sync numbers only):** Lowest code effort, but preserves all over-engineered layers.

## 5. Summary of Approved Changes
1. **`config.py`:** Keep `SEED = 42`; set `CV_FOLDS = 10`, `CV_REPEATS = 1`; replace early-stopping XGB constants with `XGB_LEARNING_RATE = 0.05` and `n_estimators: ("int", 50, 400)`; remove `ROBUSTNESS_SEEDS`, `SEARCH_STABILITY_SEEDS`, `TARGET_RECALLS`.
2. **`src/preprocess.py` & `scripts/01_prepare_data.py`:** Unchanged.
3. **`src/models.py` & `scripts/02_tune_and_train.py`:** `make_folds(y, n_splits, seed)` via `StratifiedKFold`; single random search (`seed=42`); symmetric `score_xgb_config` fitting full `Pipeline` per fold without early stopping.
4. **`scripts/03_predict.py`:** 10-fold OOF (`5,634` rows, no `repeat` column) + test predictions from saved `.joblib` pipelines.
5. **`src/metrics.py` & `scripts/04_rq1_metrics.py`:** Keep threshold-free and threshold-0.5 tables and per-fold deltas; remove `give_reading()` and the `"reading"` column.
6. **`scripts/05_rq2_operating_points.py`:** Keep `top10pct`, `top20pct`, `top30pct`, `threshold0.5`, `topk_sweep` (5–50%), `threshold_sweep`, `confusion_top20_test`, and `rq2_reading`; remove `recall-target` and `threshold_for_target_recall`.
7. **`scripts/05b_permutation_importance.py`:** Use `cfg.MODEL_DIR`; keep `permutation_importance.csv` (Fig 5a) and `tenure_fit.csv` (Fig 5b); drop `lr_odds_ratios.csv`.
8. **`scripts/06_make_figures.py` & `results/figure_captions.md`:** Generate `fig1`, `fig3` (10-fold OOF), `fig4` (balanced row 2 confusion matrices), `fig5`; drop `fig3_test`; sync captions to fresh CSV numbers.
9. **Cleanup, Notebooks, Tests & Docs:** Remove Step 07 (`07_robustness_summary.py`, `run_robustness.sh`), replace 8 intermediate notebooks with `notebooks/01_results_walkthrough.ipynb` (keeping `00_eda.ipynb`), update `tests/`, `run_all.sh`, `README.md`, and `HANDOFF.md`.
