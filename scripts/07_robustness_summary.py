"""Step 07: collect the results of the three seeds into one table (nothing is modelled here).

Input : results/tables, results/logs, data/processed          (main seed 42)
        results/seed_<n>/tables, logs, and data/processed/seed_<n>   (other seeds)
Output: results/tables/robustness_summary.csv     (long table: seed, section, name, value)
        results/tables/robustness_conclusions.csv (does each reading agree with the main seed?)
"""

import json
import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config as cfg


MAIN_SEED = cfg.ROBUSTNESS_SEEDS[0]
OUT_DIR = cfg.ROOT / "results" / "tables"   # the summary always goes to the main tables folder
TUNED_METRICS = ["pr_auc", "roc_auc", "log_loss", "brier", "accuracy", "precision", "recall", "f1"]


# 1. Where the files of each seed live
def get_folders(seed):
    """Return (processed folder, results folder) of one seed."""
    if seed == MAIN_SEED:
        return cfg.ROOT / "data" / "processed", cfg.ROOT / "results"

    return cfg.ROOT / "data" / "processed" / f"seed_{seed}", cfg.ROOT / "results" / f"seed_{seed}"


# 2. Small helper: add one row to the long table
def add(rows, seed, section, name, value):
    """Add one (seed, section, name, value) row."""
    rows.append({"seed": seed, "section": section, "name": name, "value": value})


# 3. One function per block of the summary
def collect_data_sizes(rows, seed, processed_dir):
    """Train/test sizes and churn rate."""
    for part in ["train", "test"]:
        data = pd.read_csv(processed_dir / (part + ".csv"))
        add(rows, seed, "data", part + "_rows", len(data))
        add(rows, seed, "data", part + "_churn_rate", data[cfg.TARGET].mean())


def collect_tuning(rows, seed, results_dir):
    """Best LR C, best XGB settings, tree count and CV log-loss of both tuned models."""
    log = json.loads((results_dir / "logs" / "tuning.json").read_text(encoding="utf-8"))

    add(rows, seed, "tuning", "lr_best_C", log["lr"]["best_C"])
    add(rows, seed, "tuning", "lr_cv_logloss", log["lr"]["best_cv_logloss"])
    add(rows, seed, "tuning", "xgb_cv_logloss", log["xgb_primary"]["best_cv_logloss"])
    add(rows, seed, "tuning", "xgb_n_trees", log["xgb_primary"]["best_n_trees"])

    for name, value in log["xgb_primary"]["best_params"].items():
        add(rows, seed, "tuning", "xgb_" + name, value)

    add(rows, seed, "tuning", "xgb_stability_gap", log["xgb_stability_gap"])


def collect_table1(rows, seed, tables_dir):
    """Fold-mean and test value of the four threshold-free metrics, tuned LR and XGB."""
    table1 = pd.read_csv(tables_dir / "table1_threshold_free.csv")

    for model in ["LR", "XGB"]:
        for metric in ["pr_auc", "roc_auc", "log_loss", "brier"]:
            row = table1[(table1["model"] == model) & (table1["metric"] == metric)].iloc[0]
            add(rows, seed, "table1", f"{model}_{metric}_fold_mean", row["fold_mean"])
            add(rows, seed, "table1", f"{model}_{metric}_test", row["test"])


def collect_rq1(rows, seed, tables_dir):
    """RQ1 delta summary rows of the tuned pair: mean, SD, folds positive, reading."""
    summary = pd.read_csv(tables_dir / "rq1_delta_summary.csv")
    tuned = summary[summary["pair"] == "tuned"]

    for _, row in tuned.iterrows():
        metric = row["metric"]
        add(rows, seed, "rq1", metric + "_mean_delta", row["mean_delta"])
        add(rows, seed, "rq1", metric + "_sd_delta", row["sd_delta"])
        add(rows, seed, "rq1", metric + "_n_folds_positive", row["n_folds_positive"])
        add(rows, seed, "rq1", metric + "_reading", row["reading"])


def collect_rq2(rows, seed, tables_dir):
    """RQ2 reading, and test recall/precision of both models at top-20%."""
    reading = pd.read_csv(tables_dir / "rq2_reading.csv").iloc[0]

    add(rows, seed, "rq2", "fraction_k_positive", reading["fraction_k_positive"])
    add(rows, seed, "rq2", "min_mean_delta_recall", reading["min_mean_delta_recall"])
    add(rows, seed, "rq2", "max_mean_delta_recall", reading["max_mean_delta_recall"])
    add(rows, seed, "rq2", "reading", reading["reading"])

    table2 = pd.read_csv(tables_dir / "table2_operating_points.csv")

    for model in ["LR", "XGB"]:
        row = table2[(table2["model"] == model) & (table2["operating_point"] == "top20pct")].iloc[0]
        add(rows, seed, "table2", f"{model}_top20_recall", row["recall"])
        add(rows, seed, "table2", f"{model}_top20_precision", row["precision"])


# 4. Build the summary for all seeds
rows = []

for seed in cfg.ROBUSTNESS_SEEDS:
    processed_dir, results_dir = get_folders(seed)
    tables_dir = results_dir / "tables"

    collect_data_sizes(rows, seed, processed_dir)
    collect_tuning(rows, seed, results_dir)
    collect_table1(rows, seed, tables_dir)
    collect_rq1(rows, seed, tables_dir)
    collect_rq2(rows, seed, tables_dir)

summary = pd.DataFrame(rows)
summary.to_csv(OUT_DIR / "robustness_summary.csv", index=False)


# 5. Conclusions: does each reading agree with the main seed?
def get_value(seed, section, name):
    """Look up one value in the long table."""
    chosen = summary[(summary["seed"] == seed) & (summary["section"] == section) & (summary["name"] == name)]
    return chosen["value"].iloc[0]


def make_conclusion_row(seed, question, metric, main_reading, this_reading):
    """One row: the reading of this seed next to the main seed's reading."""
    return {
        "seed": seed,
        "question": question,
        "metric": metric,
        "main_seed_reading": main_reading,
        "reading": this_reading,
        "agree": "yes" if this_reading == main_reading else "no",
    }


conclusion_rows = []

for seed in cfg.ROBUSTNESS_SEEDS:
    for metric in TUNED_METRICS:
        main_reading = get_value(MAIN_SEED, "rq1", metric + "_reading")
        this_reading = get_value(seed, "rq1", metric + "_reading")
        conclusion_rows.append(make_conclusion_row(seed, "RQ1", metric, main_reading, this_reading))

    main_label = get_value(MAIN_SEED, "rq2", "reading")
    this_label = get_value(seed, "rq2", "reading")
    conclusion_rows.append(make_conclusion_row(seed, "RQ2", "recall_top_k", main_label, this_label))

conclusions = pd.DataFrame(conclusion_rows)
conclusions.to_csv(OUT_DIR / "robustness_conclusions.csv", index=False)


# 6. Print a readable summary
wide = summary.pivot(index=["section", "name"], columns="seed", values="value")
order = summary[summary["seed"] == MAIN_SEED].set_index(["section", "name"]).index
wide = wide.reindex(order)

print(wide.to_string())
print()

changed = conclusions[conclusions["agree"] == "no"]

if changed.empty:
    print("No conclusion changes across seeds.")
else:
    print("Conclusions that CHANGE across seeds:")

    for _, row in changed.iterrows():
        print(f"  seed {row['seed']}: {row['question']} {row['metric']}: "
              f"main seed says '{row['main_seed_reading']}', this seed says '{row['reading']}'")
