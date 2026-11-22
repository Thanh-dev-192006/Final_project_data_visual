# Telco Churn: Logistic Regression vs XGBoost

Final individual project, *Research Through Data Visualisation* (FDA, NEU).

## Research questions
- **RQ1:** How much does XGBoost improve over Logistic Regression in predicting churn?
- **RQ2:** Does that advantage hold when the decision threshold / operating point changes?

## Data
IBM Telco Customer Churn (21 columns, 7,043 rows, 26.54% churn rate) in `data/raw/`. See [DATA_SOURCE.md](data/raw/DATA_SOURCE.md).

## Setup
```bash
python3.12 -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\Activate.ps1 in PowerShell
pip install -r requirements.txt
```

## Reproduce everything
```bash
bash run_all.sh
```
All seeds and tunable parameters live in `config.py` (`SEED = 42`). The pipeline runs:
1. `scripts/01_prepare_data.py` through `scripts/06_make_figures.py`
2. `pytest tests` (metric unit tests, model unit tests, and pipeline integrity / anti-leakage checks)
3. Headless execution of `notebooks/00_eda.ipynb` and `notebooks/01_results_walkthrough.ipynb`

## Script-to-output map
| Step | Script | Key outputs |
|---|---|---|
| 01 | `scripts/01_prepare_data.py` | `data/processed/train.csv` (5,634), `test.csv` (1,409) |
| 02 | `scripts/02_tune_and_train.py` | `results/models/*.joblib`, `results/logs/tuning.json` |
| 03 | `scripts/03_predict.py` | `results/predictions/oof_train.csv` (10-fold OOF), `test.csv` |
| 04 | `scripts/04_rq1_metrics.py` | `results/tables/table1_threshold_free.csv`, `table1b_threshold_0_5.csv`, `rq1_*.csv` |
| 05 | `scripts/05_rq2_operating_points.py` | `results/tables/table2_operating_points.csv`, `table2_delta.csv`, `confusion_top20_test.csv`, sweeps |
| 05b | `scripts/05b_permutation_importance.py` | `results/tables/permutation_importance.csv`, `tenure_fit.csv` |
| 06 | `scripts/06_make_figures.py` | `figures/fig1.{pdf,png}`, `fig3.{pdf,png}`, `fig4.{pdf,png}`, `fig5.{pdf,png}` |
| — | Hand-drawn diagram | `figures/src_diagrams/` (Figure 2 concept diagram) |

## Key methodological choices & checks
- **Cleaning:** `TotalCharges` blanks (11 rows, all `tenure == 0` non-churners) filled with `0.0`; `"No internet service"` / `"No phone service"` collapsed into `"No"` to remove redundant collinearity.
- **No leakage:** Preprocessing transformers (`StandardScaler` for LR only, `OneHotEncoder` for both) live inside `sklearn.pipeline.Pipeline` objects fit on training rows only. The 20% stratified hold-out test set is untouched during tuning and final training.
- **Symmetric tuning:** Both models tune on the exact same 5-fold stratified CV folds optimising **log-loss** (no SMOTE or class weights, preserving probability calibration for RQ2; XGBoost fixes `learning_rate = 0.05` and tunes `n_estimators` + regularisation without early stopping inside CV).
- **Evaluation:** RQ1 and RQ2 curves/folds use a unified **10-fold stratified OOF** set (`5,634` rows, each customer once) alongside hold-out test evaluations.
- **Notebooks:** `notebooks/00_eda.ipynb` documents EDA; `notebooks/01_results_walkthrough.ipynb` walks through all saved results and figures without re-fitting models.

## Status
Pipeline simplified and verified (scripts `01`–`06`, automated `pytest` suite, figures `1, 3, 4, 5`, and walkthrough notebook). Remaining deliverables: hand-drawn Figure 2, `DATA_SOURCE.md` URL/licence metadata, IEEE paper (`paper/`), and defence slides (`slides/`).
