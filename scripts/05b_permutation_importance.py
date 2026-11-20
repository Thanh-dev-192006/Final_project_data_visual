"""Step 05b (explanation): which columns do the models rely on, and in which direction?

1. Permutation importance on the TEST set: shuffle one original column (a categorical column is ONE
   unit, not several dummies), predict again, and measure the drop in PR-AUC. Repeated 10 times.
   The loop is written by hand (not sklearn's function) so every step can be read.
2. Churn rate and mean predicted probability by tenure group (for the tenure figure).
3. Logistic Regression odds ratios = exp(coefficient).

Input : data/processed/test.csv, results/models/LR_tuned.joblib, results/models/XGB_tuned.joblib
Output: results/tables/permutation_importance.csv, tenure_fit.csv, lr_odds_ratios.csv
"""

import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config as cfg
from src import metrics


MODEL_FILES = {
    "LR": "LR_tuned.joblib",
    "XGB": "XGB_tuned.joblib",
}


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------

def score_pr_auc(model, X, y):
    """PR-AUC of a fitted pipeline on the given rows."""
    probability = model.predict_proba(X)[:, 1]
    return metrics.pr_auc(y, probability)


def shuffle_one_column(X, column, rng):
    """A COPY of X with one column shuffled. X itself is not changed."""
    X_shuffled = X.copy()
    X_shuffled[column] = rng.permutation(X[column].values)
    return X_shuffled


def permutation_drops_for_column(model, X, y, column, base_score, rng):
    """PR-AUC drop (unshuffled minus shuffled) for each repeat."""
    drops = []

    for repeat in range(cfg.PERMUTATION_REPEATS):
        X_shuffled = shuffle_one_column(X, column, rng)
        shuffled_score = score_pr_auc(model, X_shuffled, y)
        drops.append(base_score - shuffled_score)

    return drops


def permutation_importance_for_model(model_name, model, X, y):
    """Importance rows (one per original column) for one model."""
    rng = np.random.default_rng(cfg.PERMUTATION_SEED)
    base_score = score_pr_auc(model, X, y)
    rows = []

    for column in X.columns:
        drops = permutation_drops_for_column(model, X, y, column, base_score, rng)

        rows.append({
            "model": model_name,
            "feature": column,
            "mean_drop": float(np.mean(drops)),
            "sd_drop": float(np.std(drops, ddof=1)),
            "base_pr_auc": base_score,
        })

    return rows


def make_tenure_labels(bins):
    """Labels such as '0-6', '7-12', ... from the bin edges (bins are right-closed)."""
    labels = []

    for i in range(len(bins) - 1):
        low = bins[i] if i == 0 else bins[i] + 1
        labels.append(str(low) + "-" + str(bins[i + 1]))

    return labels


def find_original_column(encoded_name, original_columns):
    """Map an encoded name such as 'text__Contract_One year' back to the original column 'Contract'."""
    name = encoded_name.split("__", 1)[1]       # remove 'numbers__', 'binary__' or 'text__'

    for column in original_columns:
        if name == column or name.startswith(column + "_"):
            return column

    return name


def describe_scale(encoded_name):
    """What one unit of the odds ratio means."""
    if encoded_name.startswith("numbers__"):
        return "per 1 SD of the column"
    if encoded_name.startswith("binary__"):
        return "1 vs 0"
    return "category present vs absent (Yes/No columns: Yes vs No; other columns keep all categories, L2 shrinks them together)"


# ---------------------------------------------------------------------------
# 1. Load test data and the tuned models
# ---------------------------------------------------------------------------

test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")
y_test = test[cfg.TARGET].values
X_test = test.drop(columns=[cfg.TARGET])

models = {}
for model_name, file_name in MODEL_FILES.items():
    models[model_name] = joblib.load(cfg.ROOT / "results" / "models" / file_name)

cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
X_test_before = X_test.copy()


# ---------------------------------------------------------------------------
# 2. Permutation importance (drop in PR-AUC on the test set)
# ---------------------------------------------------------------------------

importance_rows = []

for model_name, model in models.items():
    print("permutation importance:", model_name)
    importance_rows.extend(permutation_importance_for_model(model_name, model, X_test, y_test))

importance = pd.DataFrame(importance_rows)
importance = importance.sort_values(["model", "mean_drop"], ascending=[True, False])
importance.to_csv(cfg.TABLE_DIR / "permutation_importance.csv", index=False)

assert X_test.equals(X_test_before), "X_test was changed by the permutation loop"
assert importance.groupby("model").size().eq(X_test.shape[1]).all(), "Expected one row per feature"

print(importance.round(4).to_string(index=False))
print()


# ---------------------------------------------------------------------------
# 3. Tenure fit: observed churn vs mean predicted probability, by tenure group
# ---------------------------------------------------------------------------

tenure_labels = make_tenure_labels(cfg.TENURE_BINS)
tenure_group = pd.cut(X_test["tenure"], bins=cfg.TENURE_BINS, labels=tenure_labels, include_lowest=True)

tenure_table = pd.DataFrame({
    "tenure_group": tenure_group,
    "churn": y_test,
    "LR": models["LR"].predict_proba(X_test)[:, 1],
    "XGB": models["XGB"].predict_proba(X_test)[:, 1],
})

grouped = tenure_table.groupby("tenure_group", observed=True)
tenure_fit = pd.DataFrame({
    "n": grouped.size(),
    "observed_churn_rate": grouped["churn"].mean(),
    "mean_pred_LR": grouped["LR"].mean(),
    "mean_pred_XGB": grouped["XGB"].mean(),
}).reset_index()

tenure_fit.to_csv(cfg.TABLE_DIR / "tenure_fit.csv", index=False)

assert tenure_fit["n"].sum() == len(X_test), "Some customers fall outside the tenure groups"

print(tenure_fit.round(4).to_string(index=False))
print()


# ---------------------------------------------------------------------------
# 4. Logistic Regression odds ratios
# ---------------------------------------------------------------------------

lr_pipeline = models["LR"]
encoded_names = lr_pipeline.named_steps["prepare"].get_feature_names_out()
coefficients = lr_pipeline.named_steps["model"].coef_[0]

odds_rows = []
for encoded_name, coefficient in zip(encoded_names, coefficients):
    odds_rows.append({
        "encoded_feature": encoded_name,
        "original_feature": find_original_column(encoded_name, list(X_test.columns)),
        "coefficient": float(coefficient),
        "odds_ratio": float(np.exp(coefficient)),
        "scale": describe_scale(encoded_name),
    })

odds = pd.DataFrame(odds_rows)
odds = odds.sort_values("odds_ratio", ascending=False)
odds.to_csv(cfg.TABLE_DIR / "lr_odds_ratios.csv", index=False)

print(odds.round(4).to_string(index=False))
