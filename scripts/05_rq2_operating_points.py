"""Step 05 (RQ2): does XGBoost's advantage hold when the operating point changes?

Models: tuned LR and tuned XGBoost only. Operating points:
- top-k%       : contact the k% of customers with the highest predicted risk (same budget)
- threshold 0.5: reference only (shows why raw threshold comparison can be unequal)

Input : results/predictions/oof_train.csv, results/predictions/test.csv
Output (results/tables/): table2_operating_points.csv, table2_delta.csv, topk_sweep_oof_folds.csv,
        topk_sweep_test.csv, threshold_sweep.csv, confusion_top20_test.csv, rq2_reading.csv
"""

import sys
from pathlib import Path

# Let Python find config.py and src/ when this file is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src import metrics


MODEL_NAMES = ["LR", "XGB"]


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------

def split_into_folds(oof):
    """List of 10 validation tables, ordered by fold number."""
    return [oof[oof["fold"] == fold] for fold in range(cfg.CV_FOLDS)]


def percent_steps(start, stop, step):
    """Integer percents from start to stop (both included). Avoids float-step rounding problems."""
    start_percent = int(round(start * 100))
    stop_percent = int(round(stop * 100))
    step_percent = int(round(step * 100))

    return list(range(start_percent, stop_percent + 1, step_percent))


def lowest_flagged_probability(p, flagged):
    """The probability of the lowest-ranked flagged customer (the cut-off that top-k implies)."""
    return float(np.min(np.asarray(p)[flagged == 1]))


def describe_flags(y, p, flagged, threshold):
    """The standard set of numbers for one group of flagged customers."""
    return {
        "threshold": threshold,
        "share_flagged": float(np.mean(flagged)),
        "precision": metrics.precision(y, flagged),
        "recall": metrics.recall(y, flagged),
        "f1": metrics.f1(y, flagged),
        "specificity": metrics.specificity(y, flagged),
        "accuracy": metrics.accuracy(y, flagged),
        "lift": metrics.lift(y, flagged),
    }


def make_topk_row(model_name, k, y, p):
    """One Table 2 row for 'flag the top k%' on the test set."""
    flagged = metrics.flag_top_k(p, k)
    row = {"model": model_name, "operating_point": "top" + str(int(round(k * 100))) + "pct", "kind": "top-k"}
    row.update(describe_flags(y, p, flagged, lowest_flagged_probability(p, flagged)))
    return row


def make_threshold_row(model_name, threshold, y, p):
    """One Table 2 row for a fixed probability threshold on the test set."""
    flagged = metrics.flag_by_threshold(p, threshold)
    row = {"model": model_name, "operating_point": "threshold" + str(threshold), "kind": "threshold"}
    row.update(describe_flags(y, p, flagged, threshold))
    return row


def metric_at_top_k(metric_name, y, p, k):
    """Recall or precision of the top k% (k is a share, e.g. 0.2)."""
    if metric_name == "recall":
        return metrics.topk_recall(y, p, k)
    if metric_name == "precision":
        return metrics.topk_precision(y, p, k)
    raise ValueError("Unknown metric: " + metric_name)


def metric_at_threshold(metric_name, y, p, threshold):
    """Recall or precision when flagging p >= threshold."""
    flagged = metrics.flag_by_threshold(p, threshold)

    if metric_name == "recall":
        return metrics.recall(y, flagged)
    if metric_name == "precision":
        return metrics.precision(y, flagged)
    raise ValueError("Unknown metric: " + metric_name)


def make_sweep_row(y, lr_p, xgb_p, k):
    """Recall, precision and delta recall of both models at one k."""
    recall_lr = metrics.topk_recall(y, lr_p, k)
    recall_xgb = metrics.topk_recall(y, xgb_p, k)

    return {
        "k_percent": int(round(k * 100)),
        "recall_LR": recall_lr,
        "recall_XGB": recall_xgb,
        "precision_LR": metrics.topk_precision(y, lr_p, k),
        "precision_XGB": metrics.topk_precision(y, xgb_p, k),
        "delta_recall": metrics.improvement("recall", recall_xgb, recall_lr),
    }


def make_threshold_sweep_rows(source, y, probabilities):
    """Precision, recall, F1 at thresholds 0.01 ... 0.99 for both models."""
    rows = []

    for model_name in MODEL_NAMES:
        for step in range(1, 100):
            threshold = step / 100
            flagged = metrics.flag_by_threshold(probabilities[model_name], threshold)

            rows.append({
                "source": source,
                "model": model_name,
                "threshold": threshold,
                "precision": metrics.precision(y, flagged),
                "recall": metrics.recall(y, flagged),
                "f1": metrics.f1(y, flagged),
            })

    return rows


def find_sign_changes(k_percents, mean_deltas):
    """The k values where the sign of the mean delta differs from the last NON-ZERO mean before it.

    A mean of exactly 0 (a tie: the fold deltas cancel out) has no sign, so it neither starts nor ends a run.
    The means are rounded before this call, so floating-point residue such as -4e-17 counts as 0.
    """
    changes = []
    last_sign = 0

    for k, value in zip(k_percents, mean_deltas):
        sign = int(np.sign(value))
        if sign == 0:
            continue
        if last_sign != 0 and sign != last_sign:
            changes.append(int(k))
        last_sign = sign

    return changes


# ---------------------------------------------------------------------------
# 1. Load predictions
# ---------------------------------------------------------------------------

oof = pd.read_csv(cfg.PRED_DIR / "oof_train.csv")
test = pd.read_csv(cfg.PRED_DIR / "test.csv")

fold_tables = split_into_folds(oof)
assert len(fold_tables) == cfg.CV_FOLDS, "Expected 10 folds"

oof_y = oof["y_true"].values
test_y = test["y_true"].values

cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Table 2: operating points (numbers from the test set)
# ---------------------------------------------------------------------------

table2_rows = []

for model_name in MODEL_NAMES:
    test_p = test[model_name].values

    for k in cfg.TOPK_TABLE:
        table2_rows.append(make_topk_row(model_name, k, test_y, test_p))

    table2_rows.append(make_threshold_row(model_name, cfg.DEFAULT_THRESHOLD, test_y, test_p))

table2 = pd.DataFrame(table2_rows)
table2.to_csv(cfg.TABLE_DIR / "table2_operating_points.csv", index=False)

print("Table 2: operating points (test set)")
print(table2.round(4).to_string(index=False))
print()


# ---------------------------------------------------------------------------
# 3. Table 2 delta: XGB improvement over LR, test value and OOF mean +- SD over 10 folds
# ---------------------------------------------------------------------------

delta_rows = []

fixed_points = []
for k in cfg.TOPK_TABLE:
    fixed_points.append(("top" + str(int(round(k * 100))) + "pct", "top-k", k))
fixed_points.append(("threshold" + str(cfg.DEFAULT_THRESHOLD), "threshold", cfg.DEFAULT_THRESHOLD))

for point_name, kind, value in fixed_points:
    for metric_name in ["recall", "precision"]:

        # Test delta
        if kind == "top-k":
            test_lr = metric_at_top_k(metric_name, test_y, test["LR"].values, value)
            test_xgb = metric_at_top_k(metric_name, test_y, test["XGB"].values, value)
        else:
            test_lr = metric_at_threshold(metric_name, test_y, test["LR"].values, value)
            test_xgb = metric_at_threshold(metric_name, test_y, test["XGB"].values, value)
        test_delta = metrics.improvement(metric_name, test_xgb, test_lr)

        # OOF delta in each of the 10 folds
        fold_deltas = []
        for fold_table in fold_tables:
            fold_y = fold_table["y_true"].values
            if kind == "top-k":
                fold_lr = metric_at_top_k(metric_name, fold_y, fold_table["LR"].values, value)
                fold_xgb = metric_at_top_k(metric_name, fold_y, fold_table["XGB"].values, value)
            else:
                fold_lr = metric_at_threshold(metric_name, fold_y, fold_table["LR"].values, value)
                fold_xgb = metric_at_threshold(metric_name, fold_y, fold_table["XGB"].values, value)
            fold_deltas.append(metrics.improvement(metric_name, fold_xgb, fold_lr))

        delta_rows.append({
            "operating_point": point_name,
            "metric": metric_name,
            "test_delta": test_delta,
            "oof_mean_delta": float(np.mean(fold_deltas)),
            "oof_sd_delta": float(np.std(fold_deltas, ddof=1)),
            "oof_n_folds_positive": int(np.sum(np.array(fold_deltas) > 0)),
        })

table2_delta = pd.DataFrame(delta_rows)
assert table2_delta.notna().all().all(), "Unexpected NaN in table2_delta"
table2_delta.to_csv(cfg.TABLE_DIR / "table2_delta.csv", index=False)

print("Table 2 delta: improvement of XGB over LR (positive = XGB better)")
print(table2_delta.round(4).to_string(index=False))
print()


# ---------------------------------------------------------------------------
# 4. Top-k sweep: per OOF fold, and on test
# ---------------------------------------------------------------------------

sweep_percents = percent_steps(*cfg.TOPK_SWEEP)

oof_sweep_rows = []

for fold_number, fold_table in enumerate(fold_tables):
    fold_y = fold_table["y_true"].values

    for percent in sweep_percents:
        row = make_sweep_row(fold_y, fold_table["LR"].values, fold_table["XGB"].values, percent / 100)
        row["fold"] = fold_number
        oof_sweep_rows.append(row)

oof_sweep = pd.DataFrame(oof_sweep_rows)
oof_sweep = oof_sweep[["fold", "k_percent", "recall_LR", "recall_XGB", "precision_LR", "precision_XGB", "delta_recall"]]
oof_sweep.to_csv(cfg.TABLE_DIR / "topk_sweep_oof_folds.csv", index=False)

test_sweep_rows = []

for percent in sweep_percents:
    test_sweep_rows.append(make_sweep_row(test_y, test["LR"].values, test["XGB"].values, percent / 100))

test_sweep = pd.DataFrame(test_sweep_rows)
test_sweep.to_csv(cfg.TABLE_DIR / "topk_sweep_test.csv", index=False)

assert len(oof_sweep) == cfg.CV_FOLDS * len(sweep_percents), "Wrong number of OOF sweep rows"
assert oof_sweep.notna().all().all(), "NaN in the OOF sweep"


# ---------------------------------------------------------------------------
# 5. Threshold sweep (OOF and test)
# ---------------------------------------------------------------------------

oof_probabilities = {name: oof[name].values for name in MODEL_NAMES}
test_probabilities = {name: test[name].values for name in MODEL_NAMES}

threshold_rows = []
threshold_rows.extend(make_threshold_sweep_rows("oof", oof_y, oof_probabilities))
threshold_rows.extend(make_threshold_sweep_rows("test", test_y, test_probabilities))

threshold_sweep = pd.DataFrame(threshold_rows)
threshold_sweep.to_csv(cfg.TABLE_DIR / "threshold_sweep.csv", index=False)

# Recall gap per threshold on pooled OOF (LR - XGB, positive = LR flags more churners): the numbers behind paper Fig. 3a (file fig4)
oof_recall = threshold_sweep[threshold_sweep["source"] == "oof"].pivot(index="threshold", columns="model", values="recall")
recall_gap = pd.DataFrame({
    "threshold": oof_recall.index,
    "recall_LR": oof_recall["LR"].values,
    "recall_XGB": oof_recall["XGB"].values,
    "recall_gap_LR_minus_XGB": (oof_recall["LR"] - oof_recall["XGB"]).values,
})
recall_gap.to_csv(cfg.TABLE_DIR / "threshold_recall_gap_oof.csv", index=False)


# ---------------------------------------------------------------------------
# 6. Confusion counts at the top 20% (fixed in advance), test set
# ---------------------------------------------------------------------------

confusion_rows = []

for model_name in MODEL_NAMES:
    flagged = metrics.flag_top_k(test[model_name].values, cfg.TOPK_FIXED_CM)
    tp, fp, fn, tn = metrics.confusion_counts(test_y, flagged)
    confusion_rows.append({"model": model_name, "tp": tp, "fp": fp, "fn": fn, "tn": tn})

confusion = pd.DataFrame(confusion_rows)
confusion.to_csv(cfg.TABLE_DIR / "confusion_top20_test.csv", index=False)

print("Confusion counts at top", cfg.TOPK_FIXED_CM, "(test)")
print(confusion.to_string(index=False))
print()


# ---------------------------------------------------------------------------
# 7. RQ2 reading: "holds" if mean delta recall > 0 at every k, else "conditional"
# ---------------------------------------------------------------------------

# Rounded to 12 decimals: recall differences are multiples of 1/(churners in a fold), so a mean that is
# exactly 0 in exact arithmetic can be stored as about 1e-17; rounding makes such ties count as 0, not as a sign.
mean_by_k = oof_sweep.groupby("k_percent")["delta_recall"].mean().round(12)
k_percents = list(mean_by_k.index)
mean_deltas = list(mean_by_k.values)

sd_by_k = oof_sweep.groupby("k_percent")["delta_recall"].std(ddof=1)
band_low = (mean_by_k - sd_by_k).values
band_high = (mean_by_k + sd_by_k).values

# Per-k summary of the fold deltas (the numbers behind the paper Fig. 3b line and band (file fig4))
sweep_summary = pd.DataFrame({
    "k_percent": k_percents,
    "mean_delta_recall": mean_deltas,
    "sd_delta_recall": sd_by_k.values,
    "band_low": band_low,
    "band_high": band_high,
})
sweep_summary.to_csv(cfg.TABLE_DIR / "topk_sweep_oof_summary.csv", index=False)

all_positive = all(value > 0 for value in mean_deltas)
sign_changes = find_sign_changes(k_percents, mean_deltas)

reading_table = pd.DataFrame([{
    "pair": "XGB vs LR (tuned)",
    "n_k_values": len(k_percents),
    "fraction_k_positive": float(np.mean([value > 0 for value in mean_deltas])),
    "min_mean_delta_recall": float(np.min(mean_deltas)),
    "max_mean_delta_recall": float(np.max(mean_deltas)),
    "reading": "holds" if all_positive else "conditional",
    "sign_change_at_k_percent": " ".join(str(k) for k in sign_changes),
    # Descriptive counts (added after seeing the results, see Methods): where is the mean above / below 0,
    # and does the +-1 SD band over the 10 folds lie fully above 0, fully below 0, or include 0?
    "n_k_mean_positive": int(np.sum(np.array(mean_deltas) > 0)),
    "n_k_mean_negative": int(np.sum(np.array(mean_deltas) < 0)),
    "n_k_mean_zero": int(np.sum(np.array(mean_deltas) == 0)),
    "n_k_band_above_zero": int(np.sum(band_low > 0)),
    "n_k_band_below_zero": int(np.sum(band_high < 0)),
    "n_k_band_includes_zero": int(np.sum((band_low <= 0) & (band_high >= 0))),
}])
reading_table.to_csv(cfg.TABLE_DIR / "rq2_reading.csv", index=False)

print("RQ2 reading (OOF sweep, delta recall = XGB - LR)")
print(reading_table.round(4).to_string(index=False))


# ---------------------------------------------------------------------------
# 8. Cumulative gains: share of churners captured when the top k% is contacted
#    (pooled 10-fold OOF predictions, and test set)
# ---------------------------------------------------------------------------

gains_percents = list(range(1, 101))
gains_rows = []

for source, source_y, source_p in [("oof", oof_y, oof_probabilities), ("test", test_y, test_probabilities)]:
    for percent in gains_percents:
        gains_rows.append({
            "source": source,
            "k_percent": percent,
            "captured_LR": metrics.topk_recall(source_y, source_p["LR"], percent / 100),
            "captured_XGB": metrics.topk_recall(source_y, source_p["XGB"], percent / 100),
        })

gains_curve = pd.DataFrame(gains_rows)
assert len(gains_curve) == 2 * len(gains_percents), "Wrong number of gains rows"
assert gains_curve.notna().all().all(), "NaN in the gains curve"
gains_curve.to_csv(cfg.TABLE_DIR / "gains_curve.csv", index=False)
