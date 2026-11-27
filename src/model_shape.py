"""Helpers that describe the SHAPE of the two tuned models (no file reading or writing).

Idea in plain words:
- Logistic regression is linear in log-odds, so one more month of tenure always adds the same amount.
- XGBoost with max_depth=1 is a sum of one-split trees ("stumps"), so it is also additive:
  the effect of tenure does not depend on the other columns, and it moves in steps.
These helpers measure that directly from the fitted pipelines.
"""

import numpy as np
import pandas as pd

PREFIXES = ("numbers__", "binary__", "text__")
PROBABILITY_CLIP = 1e-12


# ---------------------------------------------------------------------------
# 1. Log-odds and the change along one feature
# ---------------------------------------------------------------------------

def log_odds(pipeline, X):
    """log(p / (1 - p)) of the predicted churn probability, as float64."""
    p = pipeline.predict_proba(X)[:, 1].astype(np.float64)
    p = np.clip(p, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)

    return np.log(p / (1.0 - p))


def set_column_to_grid(base_rows, column, grid):
    """Stack one copy of base_rows per grid value, with `column` set to that value.

    Block g (rows g*n_base ... (g+1)*n_base - 1) holds grid[g].
    """
    blocks = []

    for value in grid:
        block = base_rows.copy()
        block[column] = value
        blocks.append(block)

    return pd.concat(blocks, ignore_index=True)


def change_along_feature(pipeline, base_rows, column, grid):
    """Change in log-odds when `column` moves along `grid`, one row per base row.

    Returns an array (n_base x len(grid)); column 0 is all zeros (reference = grid[0]).
    """
    n_base = len(base_rows)
    stacked = set_column_to_grid(base_rows, column, grid)

    values = log_odds(pipeline, stacked).reshape(len(grid), n_base).T

    return values - values[:, [0]]


def additivity_gap(changes):
    """Largest absolute difference between any two base rows (0 = identical curves)."""
    changes = np.asarray(changes)

    return float(np.max(np.abs(changes - changes[0])))


# ---------------------------------------------------------------------------
# 2. Readable feature names
# ---------------------------------------------------------------------------

def readable_feature_names(pipeline):
    """Column names after preparation, without the 'numbers__' / 'binary__' / 'text__' prefix."""
    names = pipeline.named_steps["prepare"].get_feature_names_out()
    readable = []

    for name in names:
        for prefix in PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        readable.append(name)

    return readable


def booster_feature_to_name(booster_name, names):
    """Map a booster feature name (f0, f1, ... or already a name) to the readable name."""
    if booster_name in names:
        return booster_name

    return names[int(booster_name[1:])]


# ---------------------------------------------------------------------------
# 3. Summaries of the two models
# ---------------------------------------------------------------------------

def xgb_tree_summary(pipeline):
    """Facts about the XGBoost trees, and the first tree written out."""
    names = readable_feature_names(pipeline)
    trees = pipeline.named_steps["model"].get_booster().trees_to_dataframe()

    splits = trees[trees["Feature"] != "Leaf"]
    first_tree = trees[trees["Tree"] == 0]
    first_split = first_tree[first_tree["Feature"] != "Leaf"]

    summary = {
        "n_trees": int(trees["Tree"].nunique()),
        "max_tree_depth": int(max_depth_of_trees(trees)),
        "n_single_leaf_trees": int(count_single_leaf_trees(trees)),
        "n_distinct_split_features": int(splits["Feature"].nunique()),
    }
    summary.update(describe_first_tree(first_tree, first_split, names))

    return summary


def describe_first_tree(first_tree, first_split, names):
    """Feature, threshold and the two leaf values of the first tree (a stump)."""
    root = first_split.iloc[0]
    leaf_if_less = first_tree[first_tree["ID"] == root["Yes"]]["Gain"].iloc[0]
    leaf_otherwise = first_tree[first_tree["ID"] == root["No"]]["Gain"].iloc[0]

    return {
        "first_tree_feature": booster_feature_to_name(root["Feature"], names),
        "first_tree_threshold": float(root["Split"]),
        "first_tree_leaf_if_less": float(leaf_if_less),
        "first_tree_leaf_otherwise": float(leaf_otherwise),
    }


def max_depth_of_trees(trees):
    """Depth of the deepest tree (a single leaf has depth 0), from the Node ids."""
    depth_of = {}
    deepest = 0

    for _, row in trees.iterrows():
        if row["Feature"] == "Leaf":
            continue
        for child in (row["Yes"], row["No"]):
            parent_depth = depth_of.get(row["ID"], 0)
            depth_of[child] = parent_depth + 1
            deepest = max(deepest, parent_depth + 1)

    return deepest


def count_single_leaf_trees(trees):
    """Number of trees that are only one leaf (no split at all)."""
    nodes_per_tree = trees.groupby("Tree").size()

    return int((nodes_per_tree == 1).sum())


def lr_summary(pipeline):
    """Number of weights, intercept, and the tenure weight per month (original units)."""
    names = readable_feature_names(pipeline)
    model = pipeline.named_steps["model"]
    scaler = pipeline.named_steps["prepare"].named_transformers_["numbers"]

    scaled_weight = float(model.coef_[0][names.index("tenure")])
    scale = float(scaler.scale_[scaler.feature_names_in_.tolist().index("tenure")])

    return {
        "n_weights": int(model.coef_.shape[1]),
        "intercept": float(model.intercept_[0]),
        "tenure_weight_per_month": scaled_weight / scale,
    }
