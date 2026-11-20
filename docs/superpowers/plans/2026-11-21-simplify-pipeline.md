# Telco Churn Pipeline Simplification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simplify the Telco Churn pipeline to 10-fold single-repeat OOF evaluation, symmetric LR/XGBoost tuning, and top-k% RQ2 evaluation so code, outputs, paper, and 10-minute oral defence align 1-to-1.

**Architecture:** Preserve the clean layered pipeline (`src/` -> `scripts/01..06` -> `results/` -> `figures/`), remove Step 07 and redundant notebooks, unify OOF predictions to one row per training customer (10 folds), and remove early-stopping asymmetry from XGBoost tuning. All scripts compute and persist artefacts; notebooks remain read-only walkthroughs.

**Tech Stack:** Python 3.12.9 (`.venv`), pandas, numpy, scikit-learn, xgboost, cnsplots==0.8.0, matplotlib, pytest, nbconvert.

**Spec:** `docs/superpowers/specs/2026-11-21-simplify-pipeline-design.md`

## Global Constraints
- Execute all Python, pytest, and nbconvert commands via `.venv\Scripts\python.exe`.
- Never read or touch test labels/features in `scripts/02_tune_and_train.py` or `src/models.py`.
- Keep `notebooks/00_eda.ipynb` and `data/raw/` untouched in content.
- Render all figures at 183 mm two-column IEEE width in `.pdf` and `.png` using Okabe–Ito palette and Arial/Helvetica 6–7 pt.
- Every number in `results/figure_captions.md`, `README.md`, and `HANDOFF.md` must match freshly executed CSV/JSON outputs.

## Review Focus
- Stale references to `repeat` column, 15 folds, `fig3_test`, `lr_odds_ratios.csv`, `recall60pct`/`threshold_for_target_recall`, or `reading` column in `rq1_delta_summary.csv`.
- Hardcoded `results/models` paths or obsolete constants in `src/` / `scripts/` / `tests/`.
- Visual clipping, legend overlap, or awkward blank row-2 layout in `figures/fig4.png` after layout adjustment.
- Any leakage risk from removing `early_stopping_rounds` or changing `make_folds`.
- Fresh execution consistency across `run_all.sh`, `pytest`, and both notebooks (`00_eda.ipynb`, `01_results_walkthrough.ipynb`).

---

### Task 1: Simplify `config.py`, `src/models.py`, and `src/metrics.py` (TDD)
- [ ] Write failing unit tests in `tests/test_models.py` (10-fold stratified non-overlapping folds, fixed learning rate & parameter bounds, default XGB with no early stopping, symmetric `score_xgb_config`, absence of `threshold_for_target_recall`), remove `threshold_for_target_recall` tests from `tests/test_metrics.py`.
- [ ] Run `.venv\Scripts\python.exe -m pytest tests/test_models.py -v` and confirm RED.
- [ ] Update `config.py`, `src/models.py`, and `src/metrics.py` per design spec.
- [ ] Run `.venv\Scripts\python.exe -m pytest tests/test_metrics.py tests/test_models.py -v` and confirm GREEN.
- [ ] Commit changes.

### Task 2: Simplify Scripts `02`–`05b` and Run Pipeline `01`–`05b`
- [ ] Simplify `scripts/02_tune_and_train.py` (single search seed, no stability check, no early stopping trees).
- [ ] Simplify `scripts/03_predict.py` (10-fold OOF without `repeat`, test predictions).
- [ ] Simplify `scripts/04_rq1_metrics.py` (10-fold scoring, drop `give_reading` and `reading` column).
- [ ] Simplify `scripts/05_rq2_operating_points.py` (drop `recall-target` branch, keep `top-k%` and `threshold 0.5`).
- [ ] Update `scripts/05b_permutation_importance.py` (`cfg.MODEL_DIR`, drop `lr_odds_ratios.csv` and delete stale CSV).
- [ ] Run `01` through `05b` and inspect fresh CSV/JSON outputs.
- [ ] Commit changes.

### Task 3: Update `scripts/06_make_figures.py`, Regenerate Figures & Sync Captions
- [ ] Update `scripts/06_make_figures.py` (10-fold OOF source, drop `fig3_test`, balance `fig4` row 2 confusion matrices).
- [ ] Delete `figures/fig3_test.{pdf,png}` and run `scripts/06_make_figures.py`.
- [ ] Visually inspect `fig1.png`, `fig3.png`, `fig4.png`, `fig5.png` via `read_file`.
- [ ] Update `results/figure_captions.md` from freshly computed CSV values.
- [ ] Commit changes.

### Task 4: Remove Step 07 & Redundant Notebooks, Add Walkthrough Notebook, Update `tests/`, `run_all.sh`, `README.md`, `HANDOFF.md`
- [ ] Delete `scripts/07_robustness_summary.py`, `scripts/run_robustness.sh`, and notebooks `01`–`07`.
- [ ] Create `notebooks/01_results_walkthrough.ipynb`.
- [ ] Update `tests/test_pipeline_integrity.py` to match simplified 10-fold / top-k pipeline and verify figure/table artefacts.
- [ ] Update `run_all.sh`, `README.md`, and `HANDOFF.md` (including Section 17 Changelog item 21).
- [ ] Commit changes.

### Task 5: Full End-to-End Verification & Whole-Branch Review
- [ ] Execute `01`–`06`, `pytest tests -v`, and `nbconvert --execute` on `00_eda.ipynb` and `01_results_walkthrough.ipynb`.
- [ ] Dispatch fresh `research` subagent for read-only whole-branch consistency review against design spec and outputs.
- [ ] Fix any Critical/Important finding (if found), re-verify, and commit.
