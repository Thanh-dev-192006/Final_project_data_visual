"""Tests for src/model_shape.py: unit tests on tiny synthetic data, integrity tests on saved tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src import model_shape, models


GRID = np.arange(0, 73)


def make_synthetic_data(n_rows=200):
    """Synthetic customers with the column types used in src/models.py and a tenure-driven target."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({
        "tenure": rng.integers(1, 72, size=n_rows),
        "MonthlyCharges": rng.uniform(20.0, 100.0, size=n_rows),
        "TotalCharges": rng.uniform(20.0, 5000.0, size=n_rows),
        "SeniorCitizen": rng.integers(0, 2, size=n_rows),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows),
    })
    churn_chance = 0.7 - X["tenure"] / 120.0
    y = pd.Series((rng.uniform(size=n_rows) < churn_chance).astype(int))
    return X, y


def fit_small_models():
    """Fitted LR and a depth-1, 20-tree XGBoost on the synthetic data."""
    X, y = make_synthetic_data()
    lr = models.build_lr(X, 1.0).fit(X, y)
    xgb = models.build_xgb(X, {"max_depth": 1, "n_estimators": 20, "learning_rate": 0.1}).fit(X, y)
    return X, lr, xgb


def test_additivity_gap_is_zero_for_both_models():
    X, lr, xgb = fit_small_models()
    base = X.iloc[:15].reset_index(drop=True)

    for model in (lr, xgb):
        changes = model_shape.change_along_feature(model, base, "tenure", GRID)
        assert changes.shape == (15, len(GRID))
        assert np.allclose(changes[:, 0], 0.0)
        assert model_shape.additivity_gap(changes) < 1e-4


def test_lr_change_is_linear_and_xgb_change_is_steps():
    X, lr, xgb = fit_small_models()
    base = X.iloc[:3].reset_index(drop=True)

    lr_curve = model_shape.change_along_feature(lr, base, "tenure", GRID)[0]
    xgb_curve = model_shape.change_along_feature(xgb, base, "tenure", GRID)[0]

    assert np.abs(np.diff(lr_curve, n=2)).max() < 1e-6
    assert len(np.unique(np.round(xgb_curve, 6))) <= 21  # at most one new level per tree


def test_xgb_tree_summary_reports_stumps():
    _, _, xgb = fit_small_models()
    summary = model_shape.xgb_tree_summary(xgb)

    assert summary["max_tree_depth"] <= 1
    assert summary["n_trees"] == 20
    assert isinstance(summary["first_tree_feature"], str)
    assert not summary["first_tree_feature"].startswith(model_shape.PREFIXES)


def test_lr_summary_counts_weights():
    _, lr, _ = fit_small_models()
    summary = model_shape.lr_summary(lr)

    assert summary["n_weights"] == lr.named_steps["model"].coef_.shape[1]
    assert np.isfinite(summary["tenure_weight_per_month"])


# ---------- Integrity tests on saved tables ----------

def test_saved_shape_table():
    shape = pd.read_csv(cfg.TABLE_DIR / "tenure_logodds_shape.csv")

    assert len(shape) == 73
    assert shape.loc[0, "tenure"] == 0
    assert shape.loc[0, "LR"] == 0 and shape.loc[0, "XGB"] == 0


def test_saved_example_customers_match_predictions():
    examples = pd.read_csv(cfg.TABLE_DIR / "fig2_example_customers.csv")
    predictions = pd.read_csv(cfg.PRED_DIR / "test.csv")

    assert len(examples) == 3
    assert examples["percentile"].tolist() == [10, 50, 90]
    saved = predictions["LR"].values[examples["test_row"].values]
    assert np.allclose(examples["p_LR"].values, saved, atol=1e-9)


def test_saved_model_structure():
    structure = pd.read_csv(cfg.TABLE_DIR / "model_structure.csv").set_index("item")["value"]

    assert float(structure["xgb_max_tree_depth"]) == 1
    assert float(structure["xgb_n_trees"]) == 379
