"""Central configuration: every seed and tunable parameter lives here (and only here)."""
import os
from pathlib import Path

# ---------- Reproducibility ----------
MAIN_SEED = 42
SEED = int(os.environ.get("CHURN_SEED", MAIN_SEED))  # robustness runs: CHURN_SEED=123 or 2026
ROBUSTNESS_SEEDS = [42, 123, 2026]  # re-run pipeline with each as a robustness check

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"  # shared by all seeds
FIG_DIR = ROOT / "figures"

# Main seed: the usual folders. Any other seed: its own folders (results/seed_123/...), so nothing is overwritten.
if SEED == MAIN_SEED:
    PROCESSED_DIR = ROOT / "data" / "processed"
    RESULTS_DIR = ROOT / "results"
else:
    PROCESSED_DIR = ROOT / "data" / "processed" / f"seed_{SEED}"
    RESULTS_DIR = ROOT / "results" / f"seed_{SEED}"

PRED_DIR = RESULTS_DIR / "predictions"
TABLE_DIR = RESULTS_DIR / "tables"
LOG_DIR = RESULTS_DIR / "logs"
MODEL_DIR = RESULTS_DIR / "models"

# ---------- Data ----------
TARGET = "Churn"
ID_COL = "customerID"
# 11 blank TotalCharges rows (tenure == 0): default = fill with 0 (no charges accrued yet).
TOTALCHARGES_BLANK_STRATEGY = "zero"  # "zero" | "drop"
# Collapse "No internet service" / "No phone service" into "No" (already encoded by InternetService / PhoneService).
COLLAPSE_NO_SERVICE = True

# ---------- Split / CV ----------
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_REPEATS = 3

# ---------- Tuning (objective: log-loss for BOTH models) ----------

TUNE_METRIC = "neg_log_loss"
TUNE_CV_FOLDS = 5  # stratified, same folds for every config
TUNE_CV_REPEATS = 1

# LR: L2 only, one hyperparameter C (inverse penalty strength). Plain grid, ~20 values.
LR_C_GRID = [10.0 ** (-3 + 5 * i / 19) for i in range(20)]  # 1e-3 .. 1e2, log-spaced
LR_DEFAULT_C = 1.0  # baseline row

# XGBoost: random search. Spec = (kind, low, high); kinds: int, uniform, loguniform.
XGB_N_ITER = 40  # 30-50
XGB_MAX_TREES = 2000  # cap; actual number chosen by early stopping on each fold's validation part
XGB_EARLY_STOPPING_ROUNDS = 50
XGB_PARAM_SPACE = {
    "max_depth": ("int", 2, 6),
    "learning_rate": ("loguniform", 0.01, 0.2),
    "subsample": ("uniform", 0.6, 1.0),
    "colsample_bytree": ("uniform", 0.5, 1.0),
    "min_child_weight": ("int", 1, 10),
    "reg_lambda": ("loguniform", 0.1, 10.0),
}
# Final refit on full train uses the mean best iteration across folds.
# Optional search-stability check: repeat the search with these seeds; best CV log-loss should be close.
# The first one is the run seed (used for the final model); the second must differ from it.
SEARCH_STABILITY_SEEDS = [SEED, 123 if SEED != 123 else 42]

# Baseline rows for Table 1: default-hyperparameter LR (C=1) and default XGBoost (library defaults).

# ---------- RQ2 operating points ----------
TOPK_TABLE = [0.10, 0.20, 0.30]  # k% for Table 2
TOPK_SWEEP = (0.05, 0.50, 0.01)  # start, stop, step for the Fig 4b curve
TOPK_FIXED_CM = 0.20  # operating point fixed in advance for confusion matrices
TARGET_RECALLS = [0.60, 0.70, 0.80]
DEFAULT_THRESHOLD = 0.5

# ---------- Reading rule for RQ1 (fixed before seeing results) ----------
# Delta is "clear" if positive in most folds AND |mean delta| > SD of delta across folds.

# ---------- Explanation (permutation importance, step 05b) ----------
PERMUTATION_REPEATS = 10
PERMUTATION_SEED = 42
TENURE_BINS = [0, 6, 12, 24, 48, 72]  # right-closed bins: 0-6, 7-12, 13-24, 25-48, 49-72

# ---------- Figures (step 06) ----------
FIG_ONE_COL_MM = 89
FIG_TWO_COL_MM = 183
FIG_LABEL_PT = 7  # axis labels, titles, panel labels
FIG_TICK_PT = 6  # tick labels and legend text
FIG_PALETTE = "OkabeIto"  # cnsplots palette; its first two colours are COLOR_LR and COLOR_XGB
# One object = one colour in every figure (Okabe-Ito hex values).
COLOR_LR = "#E69F00"  # orange
COLOR_XGB = "#56B4E9"  # sky blue
COLOR_CHURN = "#CC79A7"  # reddish purple: churned customers
COLOR_STAYED = "#999999"  # grey: customers who stayed
COLOR_OBSERVED = "#000000"  # black: observed data
COLOR_DELTA = "#333333"  # dark grey: XGB minus LR differences
