# Telco Churn: Logistic Regression vs XGBoost

Final individual project, *Research Through Data Visualisation* (FDA, NEU).

## Research questions
- **RQ1:** How much does XGBoost improve over Logistic Regression in predicting churn?
- **RQ2:** Does that advantage hold when the decision threshold / operating point changes?

## Data
IBM Telco Customer Churn (21 columns) in `data/raw/`. See `data/raw/DATA_SOURCE.md`.

## Setup
```bash
python3.12 -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\Activate.ps1 in PowerShell
pip install -r requirements.txt
```

## Re-run
```bash
bash run_all.sh      # scripts 01 -> 06
```
All seeds/parameters are in `config.py`.

## Figure / table → script map
| Output | Script |
|---|---|
| `data/processed/` | `scripts/01_prepare_data.py` |
| models, best hyperparameters | `scripts/02_tune_and_train.py` |
| OOF + test predictions | `scripts/03_predict.py` |
| Table 1, per-fold Δ | `scripts/04_rq1_metrics.py` |
| Table 2, threshold sweep | `scripts/05_rq2_operating_points.py` |
| Figures 1, 3, 4, 5 | `scripts/06_make_figures.py` |
| Figure 2 (concept diagram) | drawn by hand, source in `figures/src_diagrams/` |

## Assumptions / checks
TODO (fill as the pipeline is built): TotalCharges handling, no leakage, same features/splits for both
models, test set read only in scripts 04 and 05, robustness over 3 seeds.

## Status
Scaffold only. Scripts and `src/` modules are not implemented yet.
