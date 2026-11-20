"""Step 02: tune both models on the TRAIN set only, then fit the final models.

Input : data/processed/train.csv   (the test set is NOT read here)
Output: results/models/*.joblib, results/logs/tuning.json

Both models are tuned with the same score (log-loss) on the same folds.
"""

import json
import platform
import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

import config as cfg
from src.models import build_all_models, make_folds, tune_lr, tune_xgb


# 1. Load the training data and split it into features (X) and target (y)
train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
y = train[cfg.TARGET]
X = train.drop(columns=[cfg.TARGET])


# 2. Make the CV folds once; every config and both models use these same folds
folds = make_folds(y, cfg.TUNE_CV_FOLDS, cfg.TUNE_CV_REPEATS, cfg.SEED)


# 3. Tune Logistic Regression: try each C in the grid
print("Tuning Logistic Regression ...")
lr_result = tune_lr(X, y, folds)
print("  best C:", round(lr_result["best_C"], 3),
      "| CV log-loss:", round(lr_result["best_cv_logloss"], 5))


# 4. Tune XGBoost: random search, repeated with each search seed (stability check)
xgb_runs = []

for search_seed in cfg.SEARCH_STABILITY_SEEDS:
    print("Tuning XGBoost, search seed", search_seed, "...")
    run = tune_xgb(X, y, folds, search_seed)

    print("  best CV log-loss:", round(run["best_cv_logloss"], 5),
          "| trees:", run["best_n_trees"],
          "| max_depth:", run["best_params"]["max_depth"])
    xgb_runs.append(run)

# The run with the main seed is the one we use. The other run only checks stability.
main_run = [run for run in xgb_runs if run["search_seed"] == cfg.SEED][0]

scores = [run["best_cv_logloss"] for run in xgb_runs]
stability_gap = max(scores) - min(scores)
print("Stability gap between the search seeds:", round(stability_gap, 5))


# 5. Fit the final models on the FULL training set with the chosen settings
final_models = build_all_models(X, lr_result["best_C"], main_run["best_params"], main_run["best_n_trees"])

cfg.MODEL_DIR.mkdir(parents=True, exist_ok=True)

for name, model in final_models.items():
    model.fit(X, y)
    joblib.dump(model, cfg.MODEL_DIR / (name + ".joblib"))


# 6. Save everything needed to reproduce and explain the choices
log = {
    "seed": cfg.SEED,
    "versions": {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    },
    "tuning_cv": {"folds": cfg.TUNE_CV_FOLDS, "repeats": cfg.TUNE_CV_REPEATS, "metric": "log_loss"},
    "lr": lr_result,
    "xgb_primary": main_run,
    "xgb_stability": [
        {
            "search_seed": run["search_seed"],
            "best_cv_logloss": run["best_cv_logloss"],
            "best_params": run["best_params"],
            "best_n_trees": run["best_n_trees"],
        }
        for run in xgb_runs
    ],
    "xgb_stability_gap": stability_gap,
}

cfg.LOG_DIR.mkdir(parents=True, exist_ok=True)
(cfg.LOG_DIR / "tuning.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

print("Saved models to results/models/ and log to results/logs/tuning.json")
