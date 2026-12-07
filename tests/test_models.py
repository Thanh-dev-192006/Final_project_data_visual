"""Unit tests for simplified src/models.py, config.py, and src/metrics.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src import metrics, models


def make_synthetic_data(n_rows=40):
    """Small synthetic DataFrame matching the 3 column types in src/models.py."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "tenure": rng.integers(1, 72, size=n_rows),
        "MonthlyCharges": rng.uniform(20.0, 100.0, size=n_rows),
        "TotalCharges": rng.uniform(20.0, 5000.0, size=n_rows),
        "SeniorCitizen": rng.integers(0, 2, size=n_rows),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows),
    })
    y = pd.Series(rng.integers(0, 2, size=n_rows))
    # Guarantee enough positives/negatives for 10 folds
    y.iloc[:20] = 0
    y.iloc[20:] = 1
    return X, y


def test_make_folds_stratified_non_overlapping():
    _, y = make_synthetic_data(40)
    folds = models.make_folds(y, n_splits=10, seed=42)

    assert len(folds) == 10
    validated = []
    for train_rows, valid_rows in folds:
        assert len(set(train_rows) & set(valid_rows)) == 0
        validated.extend(valid_rows)
    assert len(validated) == len(y)
    assert len(set(validated)) == len(y)


def test_draw_xgb_params_uses_fixed_lr_and_bounds():
    rng = np.random.default_rng(cfg.SEED)
    params = models.draw_xgb_params(rng)

    assert params["learning_rate"] == cfg.XGB_LEARNING_RATE == 0.05
    assert set(cfg.XGB_PARAM_SPACE) <= set(params)
    for name, (_kind, low, high) in cfg.XGB_PARAM_SPACE.items():
        assert low <= params[name] <= high, name


def test_draw_xgb_params_stays_in_bounds_over_many_draws():
    rng = np.random.default_rng(cfg.SEED)
    for _ in range(200):
        params = models.draw_xgb_params(rng)
        for name, (_kind, low, high) in cfg.XGB_PARAM_SPACE.items():
            assert low <= params[name] <= high, name


def test_xgb_param_space_matches_reported_ranges():
    # Ranges stated in the paper appendix (Table V) and HANDOFF section 4.b.
    assert cfg.XGB_PARAM_SPACE == {
        "n_estimators": ("int", 50, 400),
        "max_depth": ("int", 1, 6),
        "subsample": ("uniform", 0.5, 1.0),
        "colsample_bytree": ("uniform", 0.5, 1.0),
        "min_child_weight": ("int", 1, 30),
        "reg_lambda": ("loguniform", 0.1, 100.0),
    }


def test_build_xgb_defaults_have_no_early_stopping():
    X, _ = make_synthetic_data(20)
    pipe = models.build_xgb(X, {})
    clf = pipe.named_steps["model"]

    assert clf.n_estimators == 100
    assert clf.max_depth == 6
    assert clf.learning_rate == 0.3
    assert clf.early_stopping_rounds is None


def test_score_xgb_config_returns_mean_and_sd():
    X, y = make_synthetic_data(40)
    folds = models.make_folds(y, n_splits=5, seed=42)
    params = {
        "n_estimators": 20,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 2,
        "reg_lambda": 1.0,
    }
    mean_ll, sd_ll = models.score_xgb_config(X, y, folds, params)

    assert isinstance(mean_ll, float) and np.isfinite(mean_ll) and mean_ll > 0
    assert isinstance(sd_ll, float) and np.isfinite(sd_ll) and sd_ll >= 0


def test_metrics_has_no_target_recall_helper():
    assert not hasattr(metrics, "threshold_for_target_recall")
