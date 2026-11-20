"""Step 04 (RQ1): how much does XGBoost improve over Logistic Regression?

Every metric is scored on each of the 15 validation folds separately (on that fold's own rows),
then summarised as mean and SD over the folds. The test value is scored once on the test set.

Sign convention (HANDOFF section 5): improvement is positive when XGBoost is better.
For log-loss and Brier (lower is better) improvement = LR - XGB, for the others XGB - LR.

Reading rule (fixed in advance): the improvement is "clear" if it is positive in MORE THAN HALF
of the folds AND the mean improvement is larger than the SD of the improvement.
Note for the report: the SD is taken across the 15 fold improvements of the repeated CV.
The folds overlap, so they are not independent: no t-test is used.

Input : data/processed/train.csv, results/predictions/oof_train.csv, results/predictions/test.csv
Output: results/tables/table1_threshold_free.csv, table1b_threshold_0_5.csv,
        rq1_fold_deltas.csv, rq1_delta_summary.csv
"""

import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src import metrics
from src.models import make_folds


# Model names as written in the prediction files, plus the dummy baseline
MODEL_NAMES = ["dummy", "LR_default", "XGB_default", "LR", "XGB"]

# The two comparisons: (name, XGB column, LR column)
PAIRS = [
    ("tuned", "XGB", "LR"),
    ("default", "XGB_default", "LR_default"),
]

THRESHOLD_FREE_METRICS = ["pr_auc", "roc_auc", "log_loss", "brier"]
THRESHOLD_METRICS = ["accuracy", "precision", "recall", "f1"]
ALL_METRICS = THRESHOLD_FREE_METRICS + THRESHOLD_METRICS


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------

def score_one_metric(metric_name, y, p):
    """Score one metric. Threshold metrics use the default threshold from config."""
    if metric_name == "pr_auc":
        return metrics.pr_auc(y, p)
    if metric_name == "roc_auc":
        return metrics.roc_auc(y, p)
    if metric_name == "log_loss":
        return metrics.log_loss(y, p)
    if metric_name == "brier":
        return metrics.brier(y, p)

    flagged = metrics.flag_by_threshold(p, cfg.DEFAULT_THRESHOLD)

    if metric_name == "accuracy":
        return metrics.accuracy(y, flagged)
    if metric_name == "precision":
        return metrics.precision(y, flagged)
    if metric_name == "recall":
        return metrics.recall(y, flagged)
    if metric_name == "f1":
        return metrics.f1(y, flagged)

    raise ValueError("Unknown metric: " + metric_name)


def get_probability(model_name, fold_table, dummy_probability):
    """Probabilities of one model for the rows in fold_table. The dummy predicts one constant."""
    if model_name == "dummy":
        return np.full(len(fold_table), dummy_probability)

    return fold_table[model_name].values


def score_one_fold(fold_table, dummy_probability, fold_number):
    """Score every model and metric on one fold. Returns a list of small dictionaries."""
    rows = []
    y = fold_table["y_true"].values

    for model_name in MODEL_NAMES:
        p = get_probability(model_name, fold_table, dummy_probability)

        for metric_name in ALL_METRICS:
            value = score_one_metric(metric_name, y, p)
            rows.append({"fold": fold_number, "model": model_name, "metric": metric_name, "value": value})

    return rows


def summarise_scores(fold_scores, test_scores, metric_names):
    """One row per (model, metric): mean and SD over folds (ddof=1) and the test value."""
    rows = []

    for model_name in MODEL_NAMES:
        for metric_name in metric_names:
            in_model = (fold_scores["model"] == model_name) & (fold_scores["metric"] == metric_name)
            values = fold_scores.loc[in_model, "value"]

            test_row = (test_scores["model"] == model_name) & (test_scores["metric"] == metric_name)
            test_value = test_scores.loc[test_row, "value"].iloc[0]

            rows.append({
                "model": model_name,
                "metric": metric_name,
                "fold_mean": values.mean(),
                "fold_sd": values.std(ddof=1),
                "test": test_value,
            })

    return pd.DataFrame(rows)


def make_fold_deltas(fold_scores):
    """Improvement of XGB over LR on every fold, metric and pair."""
    rows = []

    for pair_name, xgb_name, lr_name in PAIRS:
        for metric_name in ALL_METRICS:
            xgb_values = get_fold_values(fold_scores, xgb_name, metric_name)
            lr_values = get_fold_values(fold_scores, lr_name, metric_name)

            for fold_number in range(len(xgb_values)):
                delta = metrics.improvement(metric_name, xgb_values[fold_number], lr_values[fold_number])
                rows.append({"fold": fold_number, "pair": pair_name, "metric": metric_name, "delta": delta})

    return pd.DataFrame(rows)


def get_fold_values(fold_scores, model_name, metric_name):
    """The 15 fold values of one model and metric, ordered by fold number."""
    selected = fold_scores[(fold_scores["model"] == model_name) & (fold_scores["metric"] == metric_name)]
    return selected.sort_values("fold")["value"].values


def get_test_value(test_scores, model_name, metric_name):
    """The test value of one model and metric."""
    selected = test_scores[(test_scores["model"] == model_name) & (test_scores["metric"] == metric_name)]
    return selected["value"].iloc[0]


def give_reading(n_positive, n_folds, mean_delta, sd_delta):
    """'clear' if positive in more than half of the folds AND mean > SD, else 'within noise'."""
    positive_in_most_folds = n_positive > n_folds / 2
    mean_beats_sd = mean_delta > sd_delta

    if positive_in_most_folds and mean_beats_sd:
        return "clear"
    return "within noise"


def summarise_deltas(fold_deltas, fold_scores, test_scores):
    """One row per (pair, metric): mean/SD of the fold deltas, test delta, relative delta, reading."""
    rows = []

    for pair_name, xgb_name, lr_name in PAIRS:
        for metric_name in ALL_METRICS:
            selected = fold_deltas[(fold_deltas["pair"] == pair_name) & (fold_deltas["metric"] == metric_name)]
            deltas = selected["delta"].values

            mean_delta = deltas.mean()
            sd_delta = deltas.std(ddof=1)
            n_positive = int(np.sum(deltas > 0))

            test_delta = metrics.improvement(
                metric_name,
                get_test_value(test_scores, xgb_name, metric_name),
                get_test_value(test_scores, lr_name, metric_name),
            )

            lr_mean = get_fold_values(fold_scores, lr_name, metric_name).mean()
            lr_test = get_test_value(test_scores, lr_name, metric_name)

            rows.append({
                "pair": pair_name,
                "metric": metric_name,
                "mean_delta": mean_delta,
                "sd_delta": sd_delta,
                "n_folds_positive": n_positive,
                "n_folds": len(deltas),
                "test_delta": test_delta,
                "relative_delta": mean_delta / abs(lr_mean) if lr_mean != 0 else np.nan,
                "test_relative_delta": test_delta / abs(lr_test) if lr_test != 0 else np.nan,
                "reading": give_reading(n_positive, len(deltas), mean_delta, sd_delta),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Load data and rebuild the folds
# ---------------------------------------------------------------------------

train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
y_train = train[cfg.TARGET]

oof = pd.read_csv(cfg.PRED_DIR / "oof_train.csv")
test = pd.read_csv(cfg.PRED_DIR / "test.csv")

folds = make_folds(y_train, cfg.CV_FOLDS, cfg.CV_REPEATS, cfg.SEED)


# ---------------------------------------------------------------------------
# 2. Basic checks on the inputs
# ---------------------------------------------------------------------------

assert len(folds) == 15, "Expected 15 folds"
assert len(oof) == len(train) * cfg.CV_REPEATS, "OOF should have every train row once per repeat"

for repeat in range(cfg.CV_REPEATS):
    rows_in_repeat = oof.loc[oof["repeat"] == repeat, "row"]
    assert rows_in_repeat.is_unique, "A train row appears twice in one repeat"
    assert len(rows_in_repeat) == len(train), "A train row is missing in one repeat"

assert oof.notna().all().all(), "NaN in OOF predictions"
assert test.notna().all().all(), "NaN in test predictions"


# ---------------------------------------------------------------------------
# 3. Score every fold (each fold on its own validation rows)
# ---------------------------------------------------------------------------

fold_rows = []

for fold_number, (train_rows, valid_rows) in enumerate(folds):
    repeat = fold_number // cfg.CV_FOLDS
    fold = fold_number % cfg.CV_FOLDS

    # The validation rows of this fold, taken from the OOF file
    in_fold = (oof["repeat"] == repeat) & (oof["fold"] == fold)
    fold_table = oof[in_fold]
    assert set(fold_table["row"]) == set(valid_rows), "OOF fold does not match the rebuilt fold"

    # Dummy = prevalence of the fold's TRAINING rows
    dummy_probability = y_train.iloc[train_rows].mean()

    fold_rows.extend(score_one_fold(fold_table, dummy_probability, fold_number))

fold_scores = pd.DataFrame(fold_rows)

assert fold_scores["fold"].nunique() == 15, "Expected 15 folds in the scores"
assert fold_scores["value"].notna().all(), "NaN in fold scores"


# ---------------------------------------------------------------------------
# 4. Score the test set (dummy = prevalence of the full train set)
# ---------------------------------------------------------------------------

full_train_prevalence = y_train.mean()
test_scores = pd.DataFrame(score_one_fold(test, full_train_prevalence, 0))
test_scores = test_scores.drop(columns=["fold"])

assert test_scores["value"].notna().all(), "NaN in test scores"


# ---------------------------------------------------------------------------
# 5. Table 1 (threshold-free) and Table 1b (threshold 0.5)
# ---------------------------------------------------------------------------

table1 = summarise_scores(fold_scores, test_scores, THRESHOLD_FREE_METRICS)
table1b = summarise_scores(fold_scores, test_scores, THRESHOLD_METRICS)

cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
table1.to_csv(cfg.TABLE_DIR / "table1_threshold_free.csv", index=False)
table1b.to_csv(cfg.TABLE_DIR / "table1b_threshold_0_5.csv", index=False)

print("Table 1 (threshold-free), mean and SD over 15 folds, plus test")
print(table1.round(4).to_string(index=False))
print()
print("Table 1b (threshold", cfg.DEFAULT_THRESHOLD, ")")
print(table1b.round(4).to_string(index=False))
print()


# ---------------------------------------------------------------------------
# 6. Improvement of XGB over LR: per fold, then summary
# ---------------------------------------------------------------------------

fold_deltas = make_fold_deltas(fold_scores)
delta_summary = summarise_deltas(fold_deltas, fold_scores, test_scores)

fold_deltas.to_csv(cfg.TABLE_DIR / "rq1_fold_deltas.csv", index=False)
delta_summary.to_csv(cfg.TABLE_DIR / "rq1_delta_summary.csv", index=False)

assert len(fold_deltas) == 15 * len(ALL_METRICS) * len(PAIRS), "Wrong number of fold deltas"
assert fold_deltas["delta"].notna().all(), "NaN in fold deltas"

print("Improvement of XGB over LR (positive = XGB better)")
print(delta_summary.round(4).to_string(index=False))
