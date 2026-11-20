"""Step 01: clean the raw CSV and make the train / test split.

Input : data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
Output: data/processed/train.csv, data/processed/test.csv
"""

import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as cfg
from src.preprocess import clean, load_raw, split_train_test


# 1. Load and clean
raw = load_raw()
data = clean(raw)

# 2. Split (the test set is kept aside until the very end)
train, test = split_train_test(data)

# 3. Save
cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
train.to_csv(cfg.PROCESSED_DIR / "train.csv", index=False)
test.to_csv(cfg.PROCESSED_DIR / "test.csv", index=False)

# 4. Print simple checks so they appear in the run log
print("raw rows:", len(raw))
print("cleaned rows:", len(data), "| columns:", data.shape[1])
print("churn rate  all:", round(data[cfg.TARGET].mean(), 4),
      "| train:", round(train[cfg.TARGET].mean(), 4),
      "| test:", round(test[cfg.TARGET].mean(), 4))
print("train rows:", len(train), "| test rows:", len(test))

assert data.isna().sum().sum() == 0, "There are still missing values"
assert abs(train[cfg.TARGET].mean() - test[cfg.TARGET].mean()) < 0.005, "Stratification failed"
