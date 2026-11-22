"""Models and tuning for Logistic Regression (L2) and XGBoost.

Design in plain words:
- Both models are scikit-learn Pipelines: "prepare the columns" + "fit the classifier".
  Because the preparation lives inside the pipeline, it is learned on training rows only.
- Both models see the same columns and the same one-hot encoding.
  Only Logistic Regression scales the numeric columns (its penalty depends on the scale).
- Both models are tuned symmetrically with the same score (log-loss) on the same folds.
- No class weights, no resampling: they would distort the predicted probabilities (needed for RQ2).
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import config as cfg


# ---------------------------------------------------------------------------
# 1. Column groups
# ---------------------------------------------------------------------------

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def get_binary_number_columns(X):
    """Columns that are already 0/1 numbers (SeniorCitizen). They need no encoding."""
    columns = []

    for name in X.columns:
        is_number = X[name].dtype.kind in "iu"          # integer type
        is_not_continuous = name not in NUMERIC_COLUMNS

        if is_number and is_not_continuous:
            columns.append(name)

    return columns


def get_text_columns(X):
    """Columns with text categories (Contract, InternetService, ...). They get one-hot encoded."""
    binary_number_columns = get_binary_number_columns(X)
    columns = []

    for name in X.columns:
        if name not in NUMERIC_COLUMNS and name not in binary_number_columns:
            columns.append(name)

    return columns


# ---------------------------------------------------------------------------
# 2. Column preparation (one function per model)
# ---------------------------------------------------------------------------

def make_one_hot_encoder():
    """Turn each category into 0/1 columns. Yes/No columns become a single column."""
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)


def make_lr_preparation(X):
    """For Logistic Regression: scale the numbers, keep 0/1 columns, one-hot the text columns."""
    return ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC_COLUMNS),
        ("binary", "passthrough", get_binary_number_columns(X)),
        ("text", make_one_hot_encoder(), get_text_columns(X)),
    ])


def make_xgb_preparation(X):
    """For XGBoost: same columns, but numbers are NOT scaled (trees do not need it)."""
    return ColumnTransformer([
        ("numbers", "passthrough", NUMERIC_COLUMNS),
        ("binary", "passthrough", get_binary_number_columns(X)),
        ("text", make_one_hot_encoder(), get_text_columns(X)),
    ])


# ---------------------------------------------------------------------------
# 3. The two models
# ---------------------------------------------------------------------------

def build_lr(X, C):
    """Logistic Regression with L2 penalty (scikit-learn default).

    C is the INVERSE penalty strength: small C = strong penalty.
    """
    classifier = LogisticRegression(C=C, max_iter=5000, random_state=cfg.SEED)

    return Pipeline([
        ("prepare", make_lr_preparation(X)),
        ("model", classifier),
    ])


def make_xgb_classifier(params):
    """XGBoost classifier. Empty dict gives library defaults (100 trees, depth 6, lr 0.3)."""
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=params.get("n_estimators", 100),
        max_depth=params.get("max_depth", 6),
        learning_rate=params.get("learning_rate", 0.3),
        subsample=params.get("subsample", 1.0),
        colsample_bytree=params.get("colsample_bytree", 1.0),
        min_child_weight=params.get("min_child_weight", 1),
        reg_lambda=params.get("reg_lambda", 1.0),
        random_state=cfg.SEED,
        n_jobs=4,
    )


def build_xgb(X, params):
    """XGBoost pipeline with parameters from params (or library defaults if empty)."""
    return Pipeline([
        ("prepare", make_xgb_preparation(X)),
        ("model", make_xgb_classifier(params)),
    ])


def build_all_models(X, lr_C, xgb_params):
    """The four models compared in this project, each NOT yet fitted.

    - LR_tuned / XGB_tuned : settings found by tuning (step 02)
    - LR_default / XGB_default : baselines with library defaults (shows how much tuning helps)
    """
    return {
        "LR_tuned": build_lr(X, lr_C),
        "XGB_tuned": build_xgb(X, xgb_params),
        "LR_default": build_lr(X, cfg.LR_DEFAULT_C),
        "XGB_default": build_xgb(X, {}),
    }


# ---------------------------------------------------------------------------
# 4. Cross-validation folds & shared scoring helper
# ---------------------------------------------------------------------------

def make_folds(y, n_splits, seed):
    """Make the stratified folds ONCE, as a list of (train_rows, validation_rows).

    The same list is reused for every config and both models, so comparisons are fair.
    """
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy_X = np.zeros(len(y))

    return list(splitter.split(dummy_X, y))


def score_cv_logloss(model_factory, X, y, folds):
    """Average and SD of validation log-loss across CV folds."""
    scores = []

    for train_rows, valid_rows in folds:
        model = model_factory(X)
        model.fit(X.iloc[train_rows], y.iloc[train_rows])

        probability = model.predict_proba(X.iloc[valid_rows])[:, 1]
        scores.append(log_loss(y.iloc[valid_rows], probability))

    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------------------
# 5. Tuning Logistic Regression
# ---------------------------------------------------------------------------

def score_lr_for_one_C(X, y, folds, C):
    """Average validation log-loss of LR with this C, over all folds."""
    return score_cv_logloss(lambda cols: build_lr(cols, C), X, y, folds)


def tune_lr(X, y, folds):
    """Try every C in the grid. Return all scores and the best C (lowest log-loss)."""
    results = []

    for C in cfg.LR_C_GRID:
        mean_score, sd_score = score_lr_for_one_C(X, y, folds, C)
        results.append({"C": float(C), "cv_logloss": mean_score, "cv_logloss_sd": sd_score})

    best = min(results, key=lambda row: row["cv_logloss"])

    return {
        "best_C": best["C"],
        "best_cv_logloss": best["cv_logloss"],
        "grid": results,
    }


# ---------------------------------------------------------------------------
# 6. Tuning XGBoost (symmetric random search)
# ---------------------------------------------------------------------------

def draw_xgb_params(rng):
    """Draw one random set of XGBoost settings from cfg.XGB_PARAM_SPACE with fixed learning rate."""
    params = {"learning_rate": cfg.XGB_LEARNING_RATE}

    for name, (kind, low, high) in cfg.XGB_PARAM_SPACE.items():
        if kind == "int":
            params[name] = int(rng.integers(low, high + 1))
        elif kind == "uniform":
            params[name] = float(rng.uniform(low, high))
        elif kind == "loguniform":
            params[name] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        else:
            raise ValueError("Unknown range type: " + kind)

    return params


def score_xgb_config(X, y, folds, params):
    """Average validation log-loss of one XGBoost setting over all folds."""
    return score_cv_logloss(lambda cols: build_xgb(cols, params), X, y, folds)


def tune_xgb(X, y, folds, search_seed):
    """Random search: try cfg.XGB_N_ITER random settings and keep the best one."""
    rng = np.random.default_rng(search_seed)
    trials = []

    for trial_number in range(cfg.XGB_N_ITER):
        params = draw_xgb_params(rng)
        mean_score, sd_score = score_xgb_config(X, y, folds, params)

        trials.append({
            "trial": trial_number,
            "params": params,
            "cv_logloss": mean_score,
            "cv_logloss_sd": sd_score,
        })

    best = min(trials, key=lambda row: row["cv_logloss"])

    return {
        "search_seed": search_seed,
        "best_params": best["params"],
        "best_cv_logloss": best["cv_logloss"],
        "trials": trials,
    }
