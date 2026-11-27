"""Step 05c (concept figure data): the shape of the two tuned models, and three example customers.

1. Tenure curve: change in log-odds of churn when only tenure moves from 0 to 72 months,
   other columns fixed. Computed for 20 random training rows; both models are additive, so all
   20 curves must be identical (checked) and the first one is saved.
2. Example customers (selection rule): on the TEST set, the customers whose tuned-LR predicted
   probability is closest to its 10th, 50th and 90th percentile.
   Rank 1 = highest predicted risk among the test customers. "In top 20%" uses
   metrics.flag_top_k with cfg.TOPK_FIXED_CM, the same rule as the confusion matrices.
3. Model structure: number of LR weights, number and depth of XGBoost trees, the first tree.

Input : data/processed/train.csv, test.csv, results/predictions/test.csv,
        results/models/LR_tuned.joblib, XGB_tuned.joblib
Output: results/tables/tenure_logodds_shape.csv, fig2_example_customers.csv, model_structure.csv
"""

import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config as cfg
from src import metrics, model_shape


N_BASE_ROWS = 20
TENURE_GRID = np.arange(0, 73)
GAP_TOLERANCE = 1e-4
PERCENTILES = [10, 50, 90]


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------

def draw_base_rows(X_train):
    """20 training rows drawn without replacement with the project seed."""
    rng = np.random.default_rng(cfg.SEED)
    chosen = rng.choice(len(X_train), size=N_BASE_ROWS, replace=False)

    return X_train.iloc[chosen].reset_index(drop=True)


def make_shape_table(models, base_rows):
    """Tenure curves of both models (first base row); check that all base rows agree."""
    table = pd.DataFrame({"tenure": TENURE_GRID})

    for model_name, model in models.items():
        changes = model_shape.change_along_feature(model, base_rows, "tenure", TENURE_GRID)
        gap = model_shape.additivity_gap(changes)
        print("additivity gap", model_name, ":", gap)
        assert gap < GAP_TOLERANCE, "Tenure effect depends on the other columns for " + model_name
        table[model_name] = changes[0]

    return table


def rank_highest_first(p):
    """Rank of each customer by probability (1 = highest). Stable sort, same as flag_top_k."""
    order = np.argsort(-p, kind="stable")
    rank = np.empty(len(p), dtype=int)
    rank[order] = np.arange(1, len(p) + 1)

    return rank


def closest_rows(p_lr):
    """Test row closest to the 10th, 50th and 90th percentile of the LR probability."""
    rows = []

    for percentile in PERCENTILES:
        target = np.percentile(p_lr, percentile)
        rows.append(int(np.argmin(np.abs(p_lr - target))))

    return rows


def make_example_table(test, predictions):
    """One row per example customer with inputs, probabilities, ranks and top-20% flags."""
    p_lr = predictions["LR"].values
    p_xgb = predictions["XGB"].values

    rank_lr = rank_highest_first(p_lr)
    rank_xgb = rank_highest_first(p_xgb)
    top_lr = metrics.flag_top_k(p_lr, cfg.TOPK_FIXED_CM)
    top_xgb = metrics.flag_top_k(p_xgb, cfg.TOPK_FIXED_CM)

    rows = []
    for percentile, row in zip(PERCENTILES, closest_rows(p_lr)):
        rows.append({
            "percentile": percentile,
            "test_row": row,
            "tenure": int(test.loc[row, "tenure"]),
            "Contract": test.loc[row, "Contract"],
            "InternetService": test.loc[row, "InternetService"],
            "MonthlyCharges": float(test.loc[row, "MonthlyCharges"]),
            "churned": int(test.loc[row, cfg.TARGET]),
            "p_LR": float(p_lr[row]),
            "p_XGB": float(p_xgb[row]),
            "rank_LR": int(rank_lr[row]),
            "rank_XGB": int(rank_xgb[row]),
            "in_top20_LR": int(top_lr[row]),
            "in_top20_XGB": int(top_xgb[row]),
        })

    return pd.DataFrame(rows)


def make_structure_table(models, shape_table):
    """Two columns (item, value): LR and XGBoost facts used in the figure text."""
    items = {}

    for key, value in model_shape.lr_summary(models["LR"]).items():
        items["lr_" + key] = value

    for key, value in model_shape.xgb_tree_summary(models["XGB"]).items():
        items["xgb_" + key] = value

    xgb_model = models["XGB"].named_steps["model"]
    items["xgb_n_estimators"] = xgb_model.n_estimators
    items["xgb_learning_rate"] = xgb_model.learning_rate

    last = shape_table[shape_table["tenure"] == TENURE_GRID[-1]].iloc[0]
    items["lr_tenure_change_0_to_72"] = last["LR"]
    items["xgb_tenure_change_0_to_72"] = last["XGB"]

    return pd.DataFrame({"item": list(items.keys()), "value": list(items.values())})


# ---------------------------------------------------------------------------
# 1. Load data, predictions and the tuned models
# ---------------------------------------------------------------------------

train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")
predictions = pd.read_csv(cfg.PRED_DIR / "test.csv")

models = {
    "LR": joblib.load(cfg.MODEL_DIR / "LR_tuned.joblib"),
    "XGB": joblib.load(cfg.MODEL_DIR / "XGB_tuned.joblib"),
}

assert len(predictions) == len(test), "Predictions and test rows do not match"
assert np.array_equal(predictions["y_true"].values, test[cfg.TARGET].values), "Row order differs"

cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Tenure curves
# ---------------------------------------------------------------------------

base_rows = draw_base_rows(train.drop(columns=[cfg.TARGET]))
shape_table = make_shape_table(models, base_rows)
shape_table.to_csv(cfg.TABLE_DIR / "tenure_logodds_shape.csv", index=False)


# ---------------------------------------------------------------------------
# 3. Example customers
# ---------------------------------------------------------------------------

examples = make_example_table(test, predictions)
examples.to_csv(cfg.TABLE_DIR / "fig2_example_customers.csv", index=False)
print(examples.round(4).to_string(index=False))


# ---------------------------------------------------------------------------
# 4. Model structure
# ---------------------------------------------------------------------------

structure = make_structure_table(models, shape_table)
structure.to_csv(cfg.TABLE_DIR / "model_structure.csv", index=False)
print(structure.to_string(index=False))
