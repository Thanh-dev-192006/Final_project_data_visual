"""Central configuration: every seed and tunable parameter lives here (and only here)."""
from pathlib import Path

# ---------- Reproducibility ----------
SEED = 42

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = ROOT / "figures"

PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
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
CV_FOLDS = 10
CV_REPEATS = 1

# ---------- Tuning (objective: log-loss for BOTH models) ----------
TUNE_METRIC = "neg_log_loss"
TUNE_CV_FOLDS = 5  # stratified, same folds for every config

# LR: L2 only, one hyperparameter C (inverse penalty strength). Plain grid, 27 values.
LR_C_GRID = [10.0 ** (-3 + 7 * i / 26) for i in range(27)]  # 1e-3 .. 1e4, log-spaced (27 values)
LR_DEFAULT_C = 1.0  # baseline row

# XGBoost: symmetric random search over 40 configs (fixed learning rate, no early stopping in CV).
# Spec = (kind, low, high); kinds: int, uniform, loguniform.
XGB_N_ITER = 40
XGB_LEARNING_RATE = 0.05
XGB_PARAM_SPACE = {
    "n_estimators": ("int", 50, 400),
    "max_depth": ("int", 1, 6),
    "subsample": ("uniform", 0.5, 1.0),
    "colsample_bytree": ("uniform", 0.5, 1.0),
    "min_child_weight": ("int", 1, 30),
    "reg_lambda": ("loguniform", 0.1, 100.0),
}

# Baseline rows for Table 1: default-hyperparameter LR (C=1) and default XGBoost (library defaults).

# ---------- RQ2 operating points ----------
TOPK_TABLE = [0.10, 0.20, 0.30]  # k% for Table 2
TOPK_SWEEP = (0.05, 0.50, 0.01)  # start, stop, step for the Δ recall curve (paper Fig. 3b, file fig4)
TOPK_FIXED_CM = 0.20  # operating point fixed in advance for confusion matrices
DEFAULT_THRESHOLD = 0.5

# ---------- Explanation (permutation importance, step 05b) ----------
PERMUTATION_REPEATS = 10
PERMUTATION_SEED = 42
TENURE_BINS = [0, 6, 12, 24, 48, 72]  # right-closed bins: 0-6, 7-12, 13-24, 25-48, 49-72

# ---------- Figures (step 06) ----------
FIG_ONE_COL_MM = 89
FIG_TWO_COL_MM = 183
FIG_LABEL_PT = 7  # axis labels, titles, panel labels
FIG_TICK_PT = 6  # tick labels and legend text
FIG_PALETTE = "OkabeIto"  # cnsplots palette; its 2nd colour (sky blue) is replaced by COLOR_XGB after drawing
# One object = one colour in every figure (Okabe-Ito hex values).
COLOR_LR = "#E69F00"  # orange
COLOR_XGB = "#0072B2"  # dark blue: differs from orange in lightness, so the two models stay apart in greyscale
COLOR_CHURN = "#CC79A7"  # reddish purple: churned customers
COLOR_STAYED = "#999999"  # grey: customers who stayed
COLOR_OBSERVED = "#000000"  # black: observed data
COLOR_DELTA = "#333333"  # dark grey: XGB minus LR differences
