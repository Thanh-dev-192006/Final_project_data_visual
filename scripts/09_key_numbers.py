"""Build docs/key_numbers.md from saved outputs only (results/tables, results/logs/tuning.json, config.py)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

T = cfg.TABLE_DIR
OUT = cfg.ROOT / "docs" / "key_numbers.md"
L = []


def rd(name):
    return pd.read_csv(T / name)


def line(label, value, src):
    L.append(f"- {label}: **{value}**  _(source: `{src}`)_")


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def pct(x):
    return f"{100 * x:.1f}%"


def kv(df):
    return dict(zip(df["item"], df["value"]))


def pm(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


# ---------------- 1. Data
dp = rd("data_profile.csv")
d = kv(dp)
L += ["## 1. Data", ""]
for lab, key in [("Customers", "n_customers"),
                 ("Predictors (total)", "n_predictors"),
                 ("Numeric predictors", "n_numeric_predictors"),
                 ("Categorical predictors", "n_categorical_predictors"),
                 ("Blank TotalCharges", "n_blank_total_charges"),
                 ("Exact duplicate rows (without ID)", "n_exact_duplicate_rows_without_id"),
                 ("Test rows matching a train row", "n_test_rows_matching_a_train_row"),
                 ("Train n", "n_train"), ("Test n", "n_test"),
                 ("Churners train", "churners_train"), ("Churners test", "churners_test"),
                 ("Churners all", "churners_all")]:
    line(lab, f"{int(d[key])}", f"data_profile.csv:item={key}/value")
for lab, key in [("Churn rate all", "churn_rate_all"), ("Churn rate train", "churn_rate_train"),
                 ("Churn rate test", "churn_rate_test")]:
    line(lab, f"{f4(d[key])} ({pct(d[key])})", f"data_profile.csv:item={key}/value")

# ---------------- 2. EDA
cat = rd("eda_churn_by_category.csv")
ten = rd("eda_churn_by_tenure.csv")
es = kv(rd("eda_summary.csv"))
L += ["", "## 2. EDA", "", "Churn rate by category (95% Wilson CI):", ""]
for col in ["Contract", "InternetService"]:
    for _, r in cat[cat["column"] == col].iterrows():
        line(f"{col} = {r['category']}",
             f"{pct(r['rate'])} [{pct(r['ci_low'])}, {pct(r['ci_high'])}] (n={int(r['n'])}, churners={int(r['churners'])})",
             f"eda_churn_by_category.csv:column={col},category={r['category']}/rate,ci_low,ci_high")
for lab, r in [("Tenure bin first", ten.iloc[0]), ("Tenure bin last", ten.iloc[-1])]:
    line(f"{lab} ({r['bin_label']})",
         f"{pct(r['rate'])} [{pct(r['ci_low'])}, {pct(r['ci_high'])}] (n={int(r['n'])}, churners={int(r['churners'])})",
         f"eda_churn_by_tenure.csv:bin_label={r['bin_label']}/rate,ci_low,ci_high")
L.append("")
line("Median monthly charges, churned", f"{es['monthly_charges_median_churned']:.2f}",
     "eda_summary.csv:item=monthly_charges_median_churned/value")
line("Median monthly charges, stayed", f"{es['monthly_charges_median_stayed']:.2f}",
     "eda_summary.csv:item=monthly_charges_median_stayed/value")
for lab, key in [("DSL", "dsl"), ("Fiber optic", "fiber_optic"), ("No internet", "no")]:
    line(f"Mean monthly charges, {lab}", f"{es['mean_monthly_charges_' + key]:.2f}",
         f"eda_summary.csv:item=mean_monthly_charges_{key}/value")
line("Pearson r tenure vs total charges", f3(es["pearson_r_tenure_totalcharges"]),
     "eda_summary.csv:item=pearson_r_tenure_totalcharges/value")

# ---------------- 3. Tuning
tj = json.load(open(cfg.LOG_DIR / "tuning.json"))
L += ["", "## 3. Tuning", ""]
line("LR best C", f"{tj['lr']['best_C']:.2f}", "tuning.json:lr.best_C")
line("LR best CV log-loss", f4(tj["lr"]["best_cv_logloss"]), "tuning.json:lr.best_cv_logloss")
g = min(tj["lr"]["grid"], key=lambda e: abs(e["C"] - cfg.LR_DEFAULT_C))
line(f"LR CV log-loss at C closest to {cfg.LR_DEFAULT_C:g} (C={g['C']:.3f})", f4(g["cv_logloss"]),
     "tuning.json:lr.grid[C closest to config.LR_DEFAULT_C].cv_logloss")
for k, v in tj["xgb"]["best_params"].items():
    line(f"XGB best {k}", f"{v:.4g}" if isinstance(v, float) else v, f"tuning.json:xgb.best_params.{k}")
line("XGB best CV log-loss", f4(tj["xgb"]["best_cv_logloss"]), "tuning.json:xgb.best_cv_logloss")

# ---------------- 4. RQ1
t1 = rd("table1_threshold_free.csv")
ds = rd("rq1_delta_summary.csv")
metrics = ["pr_auc", "roc_auc", "log_loss", "brier"]
L += ["", "## 4. RQ1 threshold-free metrics",
      "", "Per model: fold mean ± SD (10 folds) and test. `*` = test outside fold mean ± 1 SD.", "",
      "| model | metric | fold mean ± SD | test | source |", "|---|---|---|---|---|"]
for m in ["dummy", "LR_default", "XGB_default", "LR", "XGB"]:
    for me in metrics:
        r = t1[(t1.model == m) & (t1.metric == me)].iloc[0]
        flag = " *" if abs(r["test"] - r["fold_mean"]) > r["fold_sd"] else ""
        L.append(f"| {m} | {me} | {pm(r['fold_mean'], r['fold_sd'], 4)} | {f4(r['test'])}{flag} | "
                 f"`table1_threshold_free.csv:model={m},metric={me}/fold_mean,fold_sd,test` |")
L += ["", "Paired deltas, positive = XGB better (for log-loss and Brier this equals LR loss minus XGB loss, checked against Table II means). "
      "`*` = test Δ outside Δ mean ± 1 SD.", "",
      "| pair | metric | Δ mean ± SD | folds positive | test Δ | source |", "|---|---|---|---|---|---|"]
for p in ["tuned", "default"]:
    for me in metrics:
        r = ds[(ds.pair == p) & (ds.metric == me)].iloc[0]
        flag = " *" if abs(r["test_delta"] - r["mean_delta"]) > r["sd_delta"] else ""
        L.append(f"| {p} | {me} | {pm(r['mean_delta'], r['sd_delta'], 4)} | "
                 f"{int(r['n_folds_positive'])}/{int(r['n_folds'])} | {f4(r['test_delta'])}{flag} | "
                 f"`rq1_delta_summary.csv:pair={p},metric={me}/mean_delta,sd_delta,n_folds_positive,test_delta` |")

# ---------------- 5. RQ2
op = rd("table2_operating_points.csv")
td = rd("table2_delta.csv")
rr = rd("rq2_reading.csv").iloc[0]
sw = rd("topk_sweep_oof_summary.csv")
cm = rd("confusion_top20_test.csv")
gc = rd("gains_curve.csv")
L += ["", "## 5. RQ2 operating points", "", "Table III (test set):", "",
      "| model | point | threshold | share flagged | precision | recall | F1 | specificity | accuracy | lift |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for _, r in op.iterrows():
    L.append(f"| {r['model']} | {r['operating_point']} | {f3(r['threshold'])} | {pct(r['share_flagged'])} | "
             f"{f3(r['precision'])} | {f3(r['recall'])} | {f3(r['f1'])} | {f3(r['specificity'])} | "
             f"{f3(r['accuracy'])} | {r['lift']:.2f} |")
L.append("")
L.append("_(source: `table2_operating_points.csv`, all columns/rows shown)_")
L += ["", "Δ (XGB minus LR) by operating point:", "",
      "| point | metric | test Δ | OOF mean ± SD | folds positive /10 | source |", "|---|---|---|---|---|---|"]
for _, r in td.iterrows():
    L.append(f"| {r['operating_point']} | {r['metric']} | {f4(r['test_delta'])} | "
             f"{pm(r['oof_mean_delta'], r['oof_sd_delta'], 4)} | {int(r['oof_n_folds_positive'])} | "
             f"`table2_delta.csv:operating_point={r['operating_point']},metric={r['metric']}` |")
L.append("")
n = int(rr["n_k_values"])
line("Reading", rr["reading"], "rq2_reading.csv:reading")
line("Budgets k evaluated", n, "rq2_reading.csv:n_k_values")
line("Budgets with mean Δ recall positive", f"{int(rr['n_k_mean_positive'])} of {n}", "rq2_reading.csv:n_k_mean_positive")
line("Budgets with mean Δ recall negative", f"{int(rr['n_k_mean_negative'])} of {n}", "rq2_reading.csv:n_k_mean_negative")
line("Budgets with mean Δ recall exactly 0 (tie)", f"{int(rr['n_k_mean_zero'])} of {n}", "rq2_reading.csv:n_k_mean_zero")
line("Number of sign changes", len(str(rr["sign_change_at_k_percent"]).split(",")), "rq2_reading.csv:sign_change_at_k_percent (count)")
line("Band entirely above zero", f"{int(rr['n_k_band_above_zero'])}", "rq2_reading.csv:n_k_band_above_zero")
line("Band entirely below zero", f"{int(rr['n_k_band_below_zero'])}", "rq2_reading.csv:n_k_band_below_zero")
line("Band includes zero", f"{int(rr['n_k_band_includes_zero'])} of {n}", "rq2_reading.csv:n_k_band_includes_zero")
line("Mean Δ recall range over k", f"{f4(rr['min_mean_delta_recall'])} to {f4(rr['max_mean_delta_recall'])}",
     "rq2_reading.csv:min_mean_delta_recall,max_mean_delta_recall")
line("Sign-change k (%)", ", ".join(str(rr["sign_change_at_k_percent"]).split()), "rq2_reading.csv:sign_change_at_k_percent")
k25 = sw.iloc[(sw["k_percent"] - 25).abs().argmin()]
line(f"k = {k25['k_percent']:g}% Δ recall mean ± SD", pm(k25["mean_delta_recall"], k25["sd_delta_recall"], 4),
     f"topk_sweep_oof_summary.csv:k_percent={k25['k_percent']:g}/mean_delta_recall,sd_delta_recall")
for m in ["LR", "XGB"]:
    r = op[(op.model == m) & (op.operating_point == "threshold0.5")].iloc[0]
    line(f"{m} share flagged at threshold 0.5", pct(r["share_flagged"]),
         f"table2_operating_points.csv:model={m},operating_point=threshold0.5/share_flagged")
L.append("")
L.append("Confusion counts at top 20% (test):")
L.append("")
for _, r in cm.iterrows():
    line(f"{r['model']}", f"TP={int(r['tp'])}, FP={int(r['fp'])}, FN={int(r['fn'])}, TN={int(r['tn'])}",
         f"confusion_top20_test.csv:model={r['model']}/tp,fp,fn,tn")
L.append("")
L.append("Cumulative gains (share of churners captured):")
L.append("")
for src in ["oof"]:
    for k in [10, 20, 30, 50]:
        sub = gc[gc.source == src]
        r = sub.iloc[(sub["k_percent"] - k).abs().argmin()]
        line(f"{src} k={k}% (row k={r['k_percent']:g})",
             f"LR {pct(r['captured_LR'])}, XGB {pct(r['captured_XGB'])}",
             f"gains_curve.csv:source={src},k_percent={r['k_percent']:g}/captured_LR,captured_XGB")

# ---------------- 6. Explanation
pi = rd("permutation_importance.csv")
tf = rd("tenure_fit.csv")
L += ["", "## 6. Explanation", "", "Permutation importance, top 3 per model (PR-AUC drop, mean ± SD):", ""]
for m in pi["model"].unique():
    for i, (_, r) in enumerate(pi[pi.model == m].sort_values("mean_drop", ascending=False).head(3).iterrows(), 1):
        line(f"{m} #{i} {r['feature']}", pm(r["mean_drop"], r["sd_drop"], 3),
             f"permutation_importance.csv:model={m},feature={r['feature']}/mean_drop,sd_drop")
L += ["", "Tenure fit (observed vs mean predicted churn):", "",
      "| tenure group | n | observed | mean pred LR | mean pred XGB | source |", "|---|---|---|---|---|---|"]
for _, r in tf.iterrows():
    L.append(f"| {r['tenure_group']} | {int(r['n'])} | {pct(r['observed_churn_rate'])} | "
             f"{pct(r['mean_pred_LR'])} | {pct(r['mean_pred_XGB'])} | "
             f"`tenure_fit.csv:tenure_group={r['tenure_group']}` |")

head = """# Key numbers for the defence slides

> Generated by `scripts/09_key_numbers.py` from saved outputs (results/tables/*.csv, results/logs/tuning.json, config.py). Do not edit by hand; re-run the script.

Paper numbering:

- Fig. 1 = figures/fig1 (EDA)
- Fig. 2 = figures/fig3 (RQ1: gains, PR, calibration, CV-vs-test gains)
- Fig. 3 = figures/fig4 (RQ2: threshold, budget sweep, confusion matrices)
- Fig. 4 = figures/fig5 (permutation importance, tenure fit)
- Table I data profile, II threshold-free metrics, III operating points, IV strengths/weaknesses, V hyperparameters

Config: seed={seed}, test size={ts}, CV folds={cv}, tuning folds={tcv}.
""".format(seed=cfg.SEED, ts=cfg.TEST_SIZE, cv=cfg.CV_FOLDS, tcv=cfg.TUNE_CV_FOLDS)
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(head + "\n" + "\n".join(L) + "\n", encoding="utf-8")
print(f"wrote {OUT} ({len(L)} body lines)")
