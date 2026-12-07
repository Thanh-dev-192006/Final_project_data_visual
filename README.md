# Telco Churn: Logistic Regression vs XGBoost

Final individual project, *Research Through Data Visualisation* (FDA, NEU). The project compares a tuned logistic regression (LR) with a tuned XGBoost classifier for customer churn, and reports the result as an IEEE-style paper (`../paper/main.pdf`) and defence slides (`../slides/`).

## Research questions
- **RQ1:** How much does XGBoost improve over Logistic Regression in predicting churn?
- **RQ2:** Does that advantage hold when the decision threshold / operating point changes?

## Data
Kaggle "Telco Customer Churn" (BlastChar; IBM sample data, 21 columns, 7,043 rows, 26.54% churn rate) in `data/raw/`. See [DATA_SOURCE.md](data/raw/DATA_SOURCE.md) for the source URL and access date.
Licence: "Data files © Original Authors" (as shown on the Kaggle page); used here for non-commercial coursework.

## Setup
Python **3.12** is required (`cnsplots` fails to install on 3.13).

Git Bash:
```bash
python3.12 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python -m ipykernel install --user --name telco-churn
```
PowerShell:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name telco-churn
```
The kernel name `telco-churn` is what `run_all.sh` uses to execute the notebooks.

## Reproduce everything
```bash
bash run_all.sh
```
Expected runtime: a few minutes. All seeds and tunable parameters live in `config.py` (`SEED = 42`). `run_all.sh` runs, in this order:
1. Every `scripts/0*.py` (glob order): `01`, `02`, `03`, `04`, `05`, `05b`, `06`, `08`, `09`
2. `pytest tests` (metric unit tests, model unit tests, and pipeline integrity / anti-leakage checks)
3. Headless execution of `notebooks/00_eda.ipynb` and `notebooks/01_results_walkthrough.ipynb` (kernel `telco-churn`)

## Script-to-output map
| Step | Script | Key outputs |
|---|---|---|
| 01 | `scripts/01_prepare_data.py` | `data/processed/train.csv` (5,634), `test.csv` (1,409) |
| 02 | `scripts/02_tune_and_train.py` | `results/models/*.joblib`, `results/logs/tuning.json` |
| 03 | `scripts/03_predict.py` | `results/predictions/oof_train.csv` (10-fold OOF), `test.csv` |
| 04 | `scripts/04_rq1_metrics.py` | `results/tables/table1_threshold_free.csv`, `table1b_threshold_0_5.csv`, `rq1_*.csv` |
| 05 | `scripts/05_rq2_operating_points.py` | `results/tables/table2_operating_points.csv`, `table2_delta.csv`, `confusion_top20_test.csv`, sweeps, `gains_curve.csv`, `topk_sweep_oof_summary.csv`, `threshold_recall_gap_oof.csv` |
| 05b | `scripts/05b_permutation_importance.py` | `results/tables/permutation_importance.csv`, `tenure_fit.csv` |
| 06 | `scripts/06_make_figures.py` | `figures/fig2`--`fig5` (`.pdf` and `.png`), `results/tables/calibration_bins_oof.csv` |
| 08 | `scripts/08_eda_figures.py` | `figures/fig1.{pdf,png}`, `results/tables/data_profile.csv`, `eda_churn_by_category.csv`, `eda_churn_by_tenure.csv`, `eda_summary.csv` |
| 09 | `scripts/09_key_numbers.py` | `docs/key_numbers.md` (numbers for the slides) |

Paper figure numbering matches the file names: Fig. 1 = `figures/fig1` (EDA), Fig. 2 = `fig2` (RQ1 fold differences), Fig. 3 = `fig3` (RQ1 curves), Fig. 4 = `fig4` (RQ2), Fig. 5 = `fig5` (explanation). Tables: I data profile, II threshold-free metrics, III operating points, IV strengths and weaknesses, V hyperparameters (appendix). Current figure captions are in `results/figure_captions.md`.

## Paper build and audit
The paper lives in `../paper/` alongside this repository (`../paper/main.tex`, `../paper/main.pdf`, and `../paper/figures/`).
```bash
bash scripts/audit.sh
```
This needs tectonic (`$HOME/tools/tectonic/tectonic.exe`, or set the `TECTONIC` environment variable) or `latexmk`. It compiles to `../paper/build/`, runs `../paper/check_paper.py`, checks the 3,000-word limit, runs `../paper/trace_numbers.py` (every decimal in the paper must match `results/tables`, `results/logs/tuning.json` or `config.py`) and renders the pages to `../paper/build/pages/`.

## Tests
```bash
python -m pytest tests -q
```
Covers metric functions, model construction, and pipeline integrity (no train/test leakage, saved tables consistent with captions).

## Repository layout
```
../paper/            IEEE paper source, figures/, check_paper.py, trace_numbers.py, main.pdf
../slides/           15-slide defence deck (slides_latex.pdf, slides.pptx, slides.pdf, speaker_notes.md)
config.py            seeds, grids, paths, parameters
run_all.sh           full pipeline: scripts, tests, notebooks
requirements.txt     pinned dependencies
src/                 preprocess.py, models.py, metrics.py
scripts/             01-09 pipeline scripts, audit.sh
data/raw/            original CSV and DATA_SOURCE.md
data/processed/      train.csv, test.csv
results/             tables/, predictions/, logs/, models/, figure_captions.md
figures/             fig1-fig5 (.pdf, .png)
notebooks/           00_eda, 01_results_walkthrough
docs/                key_numbers.md (generated summary of saved metrics)
tests/               pytest suite
```

## Key methodological choices & checks
- **Cleaning:** `TotalCharges` blanks (11 rows, all `tenure == 0` non-churners) filled with `0.0`; `"No internet service"` / `"No phone service"` collapsed into `"No"` to remove redundant collinearity.
- **No leakage:** Preprocessing transformers (`StandardScaler` for LR only, `OneHotEncoder` for both) live inside `sklearn.pipeline.Pipeline` objects fit on training rows only. The 20% stratified hold-out test set is untouched during tuning and final training.
- **Symmetric tuning:** Both models tune on the exact same 5-fold stratified CV folds optimising **log-loss** (no SMOTE or class weights, preserving probability calibration for RQ2; XGBoost fixes `learning_rate = 0.05` and tunes `n_estimators` + regularisation without early stopping inside CV).
- **Evaluation:** RQ1 and RQ2 curves/folds use a unified **10-fold stratified OOF** set (`5,634` rows, each customer once) alongside hold-out test evaluations. Fig. 2a is a cumulative gains curve, Fig. 2b a precision-recall curve, Fig. 2c a calibration curve, and Fig. 2d the per-fold gain with the test-set gain.
- **Notebooks:** `notebooks/00_eda.ipynb` documents EDA; `notebooks/01_results_walkthrough.ipynb` walks through all saved results and figures without re-fitting models.

## Deliverables
- `../paper/main.pdf`: the IEEE-style paper (source in `../paper/`).
- `../slides/`: defence slides (`slides_latex.pdf`, `slides.pptx`, `slides.pdf`, `speaker_notes.md`).
- `docs/key_numbers.md`: numbers for the slides, generated by `scripts/09_key_numbers.py`.
