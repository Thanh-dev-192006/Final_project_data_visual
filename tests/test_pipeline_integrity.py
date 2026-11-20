"""Integrity tests for the whole pipeline: splits, folds, predictions, leakage and metrics.

These tests only READ the saved files. They never rewrite any result.
Each docstring says which leak or logic error the test would catch.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

import config as cfg
from src.models import NUMERIC_COLUMNS, make_folds


ROOT = cfg.ROOT
MODEL_DIR = ROOT / "results" / "models"
MODEL_FILES = {"LR": "LR_tuned.joblib", "XGB": "XGB_tuned.joblib"}
N_FEATURES = 19
METRIC_FUNCTIONS = {
    "pr_auc": average_precision_score,
    "roc_auc": roc_auc_score,
    "log_loss": lambda y, p: log_loss(y, p, labels=[0, 1]),
    "brier": brier_score_loss,
}


# ---------------------------------------------------------------------------
# Shared data (read only)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def train():
    return pd.read_csv(cfg.PROCESSED_DIR / "train.csv")


@pytest.fixture(scope="module")
def test():
    return pd.read_csv(cfg.PROCESSED_DIR / "test.csv")


@pytest.fixture(scope="module")
def y_train(train):
    return train[cfg.TARGET]


@pytest.fixture(scope="module")
def folds(y_train):
    return make_folds(y_train, cfg.CV_FOLDS, cfg.CV_REPEATS, cfg.SEED)


@pytest.fixture(scope="module")
def oof():
    return pd.read_csv(cfg.PRED_DIR / "oof_train.csv")


@pytest.fixture(scope="module")
def test_pred():
    return pd.read_csv(cfg.PRED_DIR / "test.csv")


@pytest.fixture(scope="module")
def table1():
    return pd.read_csv(cfg.TABLE_DIR / "table1_threshold_free.csv")


def feature_columns(df):
    return [name for name in df.columns if name != cfg.TARGET]


# ---------------------------------------------------------------------------
# 1. Split
# ---------------------------------------------------------------------------

def test_split_sizes(train, test):
    """Wrong split ratio or lost rows would show up as different sizes."""
    assert len(train) == 5634
    assert len(test) == 1409


def test_split_has_no_id_or_index_column(train, test):
    """A customerID or saved-index column could let rows be matched across train and test."""
    for df in (train, test):
        assert cfg.ID_COL not in df.columns
        assert not any(name.lower().startswith("unnamed") for name in df.columns)


def test_split_churn_rates_are_close(y_train, test):
    """A non-stratified split would give different churn rates in train and test."""
    gap = abs(y_train.mean() - test[cfg.TARGET].mean())
    assert gap < 0.005


def test_split_train_has_no_missing_values(train):
    """Missing values in train would mean the cleaning step was skipped."""
    assert train.isna().sum().sum() == 0


def test_split_test_has_no_missing_values(test):
    """Missing values in test would mean the cleaning step was skipped."""
    assert test.isna().sum().sum() == 0


def test_split_feature_columns_are_identical(train, test):
    """Different columns or order in train and test would break the saved pipelines."""
    assert len(feature_columns(train)) == N_FEATURES
    assert feature_columns(train) == feature_columns(test)


def test_split_exact_duplicate_rows_are_rare(train, test):
    """KNOWN: a few test rows have the same features as a train row (some with another label).

    This is a property of the dataset, not a bug. We only check that it stays small.
    """
    features = feature_columns(train)
    unique_train = train.drop_duplicates(subset=features)
    merged = test.merge(unique_train[features].assign(_in_train=1), on=features, how="left")
    n_shared = int(merged["_in_train"].notna().sum())

    print("Test rows whose features also appear in train:", n_shared, "of", len(test))
    assert n_shared < 0.015 * len(test)


# ---------------------------------------------------------------------------
# 2. Folds
# ---------------------------------------------------------------------------

def test_folds_count(folds):
    """The number of folds must be 5 folds x 3 repeats."""
    assert len(folds) == cfg.CV_FOLDS * cfg.CV_REPEATS


def test_folds_train_and_validation_are_disjoint(folds):
    """Overlap between a fold's train and validation rows would be direct leakage."""
    for train_rows, valid_rows in folds:
        assert len(set(train_rows) & set(valid_rows)) == 0


def test_folds_every_row_validated_once_per_repeat(folds, y_train):
    """In each repeat every train row must be validated exactly once (no row skipped or repeated)."""
    for repeat in range(cfg.CV_REPEATS):
        repeat_folds = folds[repeat * cfg.CV_FOLDS:(repeat + 1) * cfg.CV_FOLDS]
        validated = np.concatenate([valid_rows for _, valid_rows in repeat_folds])

        assert len(validated) == len(y_train)
        assert len(np.unique(validated)) == len(y_train)


def test_folds_are_stratified(folds, y_train):
    """Unstratified folds would have very different churn rates (within 2 pp is required)."""
    overall = y_train.mean()

    for _, valid_rows in folds:
        assert abs(y_train.iloc[valid_rows].mean() - overall) < 0.02


def test_folds_repeat0_equals_tuning_folds(folds, y_train):
    """KNOWN, not a failure: repeat 0 of the evaluation folds IS the tuning split (same seed 42).

    Consequence: repeat-0 OOF scores are slightly optimistic, because tuning (C, XGB settings,
    tree count) already used these exact validation rows. Repeats 1 and 2 are fresh splits.
    The test documents this fact so nobody forgets it when reading the results.
    """
    tuning_folds = make_folds(y_train, cfg.TUNE_CV_FOLDS, cfg.TUNE_CV_REPEATS, cfg.SEED)

    for i, (tune_train, tune_valid) in enumerate(tuning_folds):
        assert np.array_equal(folds[i][0], tune_train)
        assert np.array_equal(folds[i][1], tune_valid)


# ---------------------------------------------------------------------------
# 3. OOF file
# ---------------------------------------------------------------------------

def test_oof_shape(oof, y_train):
    """One prediction per train row per repeat: 5634 x 3 = 16902 rows."""
    assert len(oof) == len(y_train) * cfg.CV_REPEATS
    assert len(oof) == 16902


def test_oof_rows_unique_within_repeat(oof, y_train):
    """A duplicated or missing row inside a repeat would bias the pooled OOF scores."""
    for repeat in range(cfg.CV_REPEATS):
        rows = oof.loc[oof["repeat"] == repeat, "row"]
        assert rows.is_unique
        assert set(rows) == set(range(len(y_train)))


def test_oof_fold_labels_match_rebuilt_folds(oof, folds):
    """Wrong fold/repeat labels would mean the OOF predictions come from different folds."""
    for repeat in range(cfg.CV_REPEATS):
        for fold in range(cfg.CV_FOLDS):
            _, valid_rows = folds[repeat * cfg.CV_FOLDS + fold]
            in_fold = (oof["repeat"] == repeat) & (oof["fold"] == fold)

            assert set(oof.loc[in_fold, "row"]) == set(valid_rows)


def test_oof_y_true_matches_train_labels(oof, y_train):
    """y_true attached to the wrong rows would silently give wrong scores."""
    assert np.array_equal(oof["y_true"].values, y_train.iloc[oof["row"].values].values)


def test_oof_probabilities_are_valid(oof):
    """Probabilities outside [0, 1] or NaN mean a broken prediction step."""
    columns = ["LR", "XGB", "LR_default", "XGB_default"]

    assert oof[columns].isna().sum().sum() == 0
    assert oof[columns].min().min() >= 0.0
    assert oof[columns].max().max() <= 1.0


# ---------------------------------------------------------------------------
# 4. Test predictions
# ---------------------------------------------------------------------------

def test_test_predictions_y_true_matches_test_labels(test_pred, test):
    """Shuffled or mismatched test labels would give wrong test scores."""
    assert len(test_pred) == len(test)
    assert np.array_equal(test_pred["y_true"].values, test[cfg.TARGET].values)


@pytest.mark.parametrize("column", ["LR", "XGB"])
def test_saved_model_reproduces_test_predictions(column, test, test_pred):
    """Saved test predictions that differ from the saved model mean a stale or mixed-up file."""
    model = joblib.load(MODEL_DIR / MODEL_FILES[column])
    X_test = test.drop(columns=[cfg.TARGET])

    probability = model.predict_proba(X_test)[:, 1]

    assert np.allclose(probability, test_pred[column].values, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. No test leakage into the fitted models
# ---------------------------------------------------------------------------

def test_lr_scaler_mean_comes_from_train_only(train):
    """A scaler fitted on train+test would have a different mean (preprocessing leak)."""
    model = joblib.load(MODEL_DIR / MODEL_FILES["LR"])
    scaler = model.named_steps["prepare"].named_transformers_["numbers"]

    train_mean = train[NUMERIC_COLUMNS].mean().values

    assert np.allclose(scaler.mean_, train_mean, rtol=1e-9, atol=1e-9)


def test_lr_scaler_mean_differs_from_train_plus_test_mean(train, test):
    """Sanity check for the test above: train+test mean is clearly different, so the check has power."""
    model = joblib.load(MODEL_DIR / MODEL_FILES["LR"])
    scaler = model.named_steps["prepare"].named_transformers_["numbers"]

    both_mean = pd.concat([train, test])[NUMERIC_COLUMNS].mean().values

    assert not np.allclose(scaler.mean_, both_mean, rtol=1e-9, atol=1e-9)


def test_lr_one_hot_categories_come_from_train_only(train, test):
    """Categories seen only in test must not appear in the fitted encoder (encoder leak)."""
    model = joblib.load(MODEL_DIR / MODEL_FILES["LR"])
    encoder = model.named_steps["prepare"].named_transformers_["text"]
    text_columns = list(encoder.feature_names_in_)

    for name, categories in zip(text_columns, encoder.categories_):
        train_categories = set(train[name].unique())
        test_categories = set(test[name].unique())
        unseen_in_train = test_categories - train_categories

        if unseen_in_train:
            print("Test has categories unseen in train for", name, ":", unseen_in_train)

        assert set(categories) == train_categories
        assert test_categories.issubset(train_categories)


# ---------------------------------------------------------------------------
# 6. Source-level guards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("relative_path", ["scripts/02_tune_and_train.py", "src/models.py"])
def test_training_code_never_mentions_test_data(relative_path):
    """Tuning and training code must not touch test data (simple text check, not a proof)."""
    text = (ROOT / relative_path).read_text(encoding="utf-8")

    for forbidden in ["test.csv", "X_test", "y_test"]:
        assert forbidden not in text, forbidden + " found in " + relative_path


# ---------------------------------------------------------------------------
# 7. Threshold choice never uses test
# ---------------------------------------------------------------------------

def test_threshold_is_chosen_from_oof_arguments_only():
    """Fail if a threshold_for_target_recall(...) call line contains the word 'test'.

    Limits: this is a text check on the source lines. It cannot see variables that were
    renamed, or a call split over several lines (only the first line is checked, and we
    require the call to be on one line). It also needs at least one call to exist.
    """
    path = ROOT / "scripts" / "05_rq2_operating_points.py"
    lines = path.read_text(encoding="utf-8").splitlines()

    call_lines = [line for line in lines if "threshold_for_target_recall(" in line and not line.strip().startswith("def ")]

    assert len(call_lines) >= 1

    for line in call_lines:
        assert line.count("(") == line.count(")"), "call is split over lines: " + line
        arguments = line[line.index("threshold_for_target_recall("):]
        assert "test" not in arguments.lower(), line
        assert "oof" in arguments.lower(), line


# ---------------------------------------------------------------------------
# 8. Permutation importance table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_name", ["LR", "XGB"])
def test_permutation_table_has_all_features(model_name):
    """A missing or extra feature would mean the permutation loop skipped or invented a column."""
    table = pd.read_csv(cfg.TABLE_DIR / "permutation_importance.csv")
    features = table.loc[table["model"] == model_name, "feature"]

    assert len(features) == N_FEATURES
    assert features.is_unique


# ---------------------------------------------------------------------------
# 9. Metric cross-check with plain sklearn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_name", ["LR", "XGB"])
@pytest.mark.parametrize("metric_name", list(METRIC_FUNCTIONS))
def test_table1_test_value_matches_sklearn(model_name, metric_name, test_pred, table1):
    """The reported test metric must equal a direct sklearn computation on test.csv predictions."""
    expected = METRIC_FUNCTIONS[metric_name](test_pred["y_true"].values, test_pred[model_name].values)
    row = table1[(table1["model"] == model_name) & (table1["metric"] == metric_name)]

    assert row["test"].iloc[0] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("model_name", ["LR", "XGB"])
@pytest.mark.parametrize("metric_name", list(METRIC_FUNCTIONS))
def test_table1_fold_mean_and_sd_match_sklearn(model_name, metric_name, oof, table1):
    """The reported fold mean and SD (ddof=1) must equal sklearn scores on each of the 15 OOF folds."""
    scores = []

    for repeat in range(cfg.CV_REPEATS):
        for fold in range(cfg.CV_FOLDS):
            in_fold = oof[(oof["repeat"] == repeat) & (oof["fold"] == fold)]
            scores.append(METRIC_FUNCTIONS[metric_name](in_fold["y_true"].values, in_fold[model_name].values))

    row = table1[(table1["model"] == model_name) & (table1["metric"] == metric_name)]

    assert row["fold_mean"].iloc[0] == pytest.approx(np.mean(scores), abs=1e-9)
    assert row["fold_sd"].iloc[0] == pytest.approx(np.std(scores, ddof=1), abs=1e-9)


# ---------------------------------------------------------------------------
# 10. Sign of the deltas
# ---------------------------------------------------------------------------

def test_tuned_test_delta_signs(table1):
    """Delta must be positive when XGB is better: LR - XGB for log-loss, XGB - LR for PR-AUC."""
    summary = pd.read_csv(cfg.TABLE_DIR / "rq1_delta_summary.csv")
    tuned = summary[summary["pair"] == "tuned"].set_index("metric")

    def test_value(model_name, metric_name):
        row = table1[(table1["model"] == model_name) & (table1["metric"] == metric_name)]
        return row["test"].iloc[0]

    expected_log_loss = test_value("LR", "log_loss") - test_value("XGB", "log_loss")
    expected_pr_auc = test_value("XGB", "pr_auc") - test_value("LR", "pr_auc")

    assert tuned.loc["log_loss", "test_delta"] == pytest.approx(expected_log_loss, abs=1e-12)
    assert tuned.loc["pr_auc", "test_delta"] == pytest.approx(expected_pr_auc, abs=1e-12)
