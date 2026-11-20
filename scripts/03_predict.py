"""Step 03: make predictions with the frozen models.

Two kinds of predictions are saved:
1. OUT-OF-FOLD (OOF) on the train set using 10-fold stratified CV (1 repeat):
   every train customer is predicted exactly once by a model that did NOT see that customer.
   Used for the fold-by-fold comparison (RQ1) and the operating-point comparison (RQ2).
2. TEST predictions from the final models (fitted on the full train set in step 02).

Hyperparameters are frozen (from results/logs/tuning.json).

Input : data/processed/train.csv, test.csv, results/logs/tuning.json, results/models/*.joblib
Output: results/predictions/oof_train.csv, results/predictions/test.csv
"""

import json
import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

import config as cfg
from src.models import build_all_models, make_folds


# Names used in the saved files (short names, easy to plot)
OUTPUT_NAMES = {
    "LR_tuned": "LR",
    "XGB_tuned": "XGB",
    "LR_default": "LR_default",
    "XGB_default": "XGB_default",
}


# 1. Load data and the frozen hyperparameters
train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")

y_train = train[cfg.TARGET]
X_train = train.drop(columns=[cfg.TARGET])

y_test = test[cfg.TARGET]
X_test = test.drop(columns=[cfg.TARGET])

tuning = json.loads((cfg.LOG_DIR / "tuning.json").read_text(encoding="utf-8"))
lr_C = tuning["lr"]["best_C"]
xgb_params = tuning["xgb"]["best_params"]


# 2. Out-of-fold predictions on the train set (10 folds, 1 repeat)
folds = make_folds(y_train, cfg.CV_FOLDS, cfg.SEED)
oof_parts = []

for fold, (train_rows, valid_rows) in enumerate(folds):
    print("fold", fold)

    part = pd.DataFrame({
        "row": valid_rows,
        "fold": fold,
        "y_true": y_train.iloc[valid_rows].values,
    })

    models = build_all_models(X_train, lr_C, xgb_params)

    for model_name, model in models.items():
        model.fit(X_train.iloc[train_rows], y_train.iloc[train_rows])
        probability_of_churn = model.predict_proba(X_train.iloc[valid_rows])[:, 1]
        part[OUTPUT_NAMES[model_name]] = probability_of_churn

    oof_parts.append(part)

oof = pd.concat(oof_parts, ignore_index=True)


# 3. Test predictions from the final models fitted on the full train set (step 02)
test_predictions = pd.DataFrame({"y_true": y_test.values})

for model_name, output_name in OUTPUT_NAMES.items():
    model = joblib.load(cfg.MODEL_DIR / (model_name + ".joblib"))
    test_predictions[output_name] = model.predict_proba(X_test)[:, 1]


# 4. Save
cfg.PRED_DIR.mkdir(parents=True, exist_ok=True)
oof.to_csv(cfg.PRED_DIR / "oof_train.csv", index=False)
test_predictions.to_csv(cfg.PRED_DIR / "test.csv", index=False)

print("OOF rows:", len(oof), "(expected", len(train), ")")
print("test rows:", len(test_predictions))

# Basic checks
model_columns = list(OUTPUT_NAMES.values())
assert len(oof) == len(train), "Each train row should appear once in OOF"
assert oof["row"].is_unique, "Duplicate row in OOF"
assert oof[model_columns].notna().all().all(), "Missing OOF predictions"
assert test_predictions[model_columns].notna().all().all(), "Missing test predictions"
