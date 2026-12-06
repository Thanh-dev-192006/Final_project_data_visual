"""Step 06: draw Figures 1, 3, 4, 5 from saved files only (no model is fitted here).

Reads:  data/processed/train.csv, results/predictions/oof_train.csv, results/tables/*.csv
Writes: figures/figN.pdf (vector, paper) and figures/figN.png (slides)
Fig 2 (technique diagram) is not part of the paper.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cnsplots as cns

import config as cfg

PANEL_W_MM = cfg.FIG_TWO_COL_MM / 2 - 22  # axes width of a 2-column panel (label and tick space is added)
PANEL_H_MM = 45
BOTTOM_MARGIN_PT = 30  # room under each panel for the x-axis label
LABEL_LR = "Logistic regression"
LABEL_XGB = "XGBoost"
DELTA_LABEL = "Gain of XGBoost"

# Readable names for dataset columns (figures never show raw column names)
FEATURE_NAMES = {
    "tenure": "Tenure", "Contract": "Contract", "InternetService": "Internet service",
    "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
    "PaymentMethod": "Payment method", "PaperlessBilling": "Paperless billing",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "TechSupport": "Tech support", "DeviceProtection": "Device protection",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "SeniorCitizen": "Senior citizen", "Partner": "Partner", "Dependents": "Dependents",
    "gender": "Gender",
}


# ---------- Small helpers ----------

def setup_style():
    """Set fonts, font sizes and the Okabe-Ito palette once."""
    cns.settings.font_sans_serif = ("Arial", "Helvetica", "DejaVu Sans")
    cns.settings.palette_qual = cfg.FIG_PALETTE
    cns.settings.title_fontsize = cfg.FIG_LABEL_PT
    cns.settings.legend_fontsize = cfg.FIG_TICK_PT


def new_figure():
    """Start a two-column (183 mm) multipanel figure."""
    return cns.multipanel(max_width=cfg.FIG_TWO_COL_MM, unit="mm")


def save_figure(name):
    """Save figures/<name>.pdf and .png at the exact canvas size; print the size."""
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.gcf()
    for ext in ["pdf", "png"]:
        cns.savefig(str(cfg.FIG_DIR / f"{name}.{ext}"), bbox_inches=None)
    width_mm = fig.get_figwidth() * 25.4
    height_mm = fig.get_figheight() * 25.4
    print(f"saved {name}: {width_mm:.1f} x {height_mm:.1f} mm")
    plt.close("all")


def read_table(name):
    """Read one results table by name."""
    return pd.read_csv(cfg.TABLE_DIR / f"{name}.csv")


def oof_predictions():
    """10-fold out-of-fold predictions on train (every customer appears once)."""
    oof = pd.read_csv(cfg.PRED_DIR / "oof_train.csv")
    return oof[["y_true", "LR", "XGB"]]


def set_unit_axis(ax, xlabel, ylabel):
    """Set axis labels (variable + unit)."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


PALETTE_SKY_BLUE = "#56b4e9"  # second Okabe-Ito colour that cnsplots uses for the second model


def restyle_xgb(ax, dashed=False, markersize=None):
    """Recolour cnsplots' second series to COLOR_XGB (dark blue); optionally dash it and enlarge markers."""
    from matplotlib.colors import to_hex
    handles = list(ax.lines)
    legend = ax.get_legend()
    if legend is not None:
        handles += list(legend.legend_handles)
    for line in handles:
        if not hasattr(line, "get_color"):
            continue
        try:
            is_xgb = to_hex(line.get_color()) == PALETTE_SKY_BLUE
        except (ValueError, TypeError):
            continue
        if is_xgb:
            line.set_color(cfg.COLOR_XGB)
            if hasattr(line, "set_markerfacecolor"):
                line.set_markerfacecolor(cfg.COLOR_XGB)
                line.set_markeredgecolor(cfg.COLOR_XGB)
            if dashed and hasattr(line, "set_linestyle"):
                line.set_linestyle((0, (4, 1.5)))
        if markersize and hasattr(line, "set_markersize"):
            line.set_markersize(markersize)
    for coll in ax.collections:
        try:
            colors = coll.get_edgecolor()
            if len(colors) and to_hex(colors[0]) == PALETTE_SKY_BLUE:
                coll.set_edgecolor(cfg.COLOR_XGB)
                coll.set_facecolor(cfg.COLOR_XGB)
        except (ValueError, TypeError, AttributeError):
            pass


def rename_legend(ax):
    """Use full model names in legends drawn by cnsplots ('LR (AP=0.66)' -> 'Logistic regression (PR-AUC 0.66)')."""
    legend = ax.get_legend()
    if legend is None:
        return
    for text in legend.get_texts():
        label = text.get_text()
        label = label.replace("XGB", LABEL_XGB).replace("LR", LABEL_LR, 1) if label.startswith(("LR", "XGB")) else label
        label = label.replace("AP=", "PR-AUC ").replace("AUC=", "AUC ").replace("Brier=", "Brier ")
        label = label.replace("Prevalence=", "No skill ")
        text.set_text(label)


# ---------- Figure 1 helpers ----------

def churn_rate_by_category(train, column, order=None):
    """Churn rate and customer count per category (TRAIN only)."""
    grouped = train.groupby(column)[cfg.TARGET].agg(rate="mean", n="size").reset_index()
    if order is None:
        grouped = grouped.sort_values("rate", ascending=False)
    else:
        grouped = grouped.set_index(column).loc[order].reset_index()
    grouped["label"] = grouped[column] + "\n(n=" + grouped["n"].astype(str) + ")"
    return grouped


def draw_churn_bars_panel(ax, train, column, xlabel_text, order=None):
    """Horizontal bars of churn rate by one categorical column, with overall rate as reference."""
    rates = churn_rate_by_category(train, column, order)
    overall = train[cfg.TARGET].mean()

    cns.barplot(data=rates, x="rate", y="label", order=list(rates["label"]), color=cfg.COLOR_CHURN, ax=ax)
    ax.axvline(overall, color="black", linestyle="--", linewidth=0.7, label=f"Overall {overall * 100:.1f}%")
    ax.set_xlim(0, 0.5)
    ax.legend(loc="center right", frameon=False)
    set_unit_axis(ax, "Churn rate", xlabel_text)


def draw_tenure_panel(ax, train):
    """Tenure distribution, split by churn (share within each group)."""
    data = train[["tenure", cfg.TARGET]].copy()
    data["Group"] = data[cfg.TARGET].map({1: "Churned", 0: "Stayed"})
    palette = {"Churned": cfg.COLOR_CHURN, "Stayed": cfg.COLOR_STAYED}

    cns.histplot(
        data=data, x="tenure", hue="Group", hue_order=["Stayed", "Churned"],
        stat="percent", common_norm=False, binwidth=6, binrange=(0, 72),
        element="step", palette=palette, alpha=0.6, ax=ax,
    )
    ax.get_legend().set_title(None)
    ax.get_legend().set_loc("upper center")
    set_unit_axis(ax, "Tenure (months)", "Share of group (%)")


FIG1_PANEL_W_MM = 48  # narrower axes: long category names are drawn left of the bars


def make_fig1():
    """Fig 1: data and problem (TRAIN only)."""
    train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")

    mp = new_figure()
    ax = mp.panel("a", width=FIG1_PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_churn_bars_panel(ax, train, "Contract", "Contract type", ["Month-to-month", "One year", "Two year"])
    ax = mp.panel("b", width=FIG1_PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_churn_bars_panel(ax, train, "InternetService", "Internet service", ["Fiber optic", "DSL", "No"])
    ax = mp.panel("c", width=FIG1_PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_churn_bars_panel(ax, train, "PaymentMethod", "Payment method")
    ax = mp.panel("d", width=FIG1_PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_tenure_panel(ax, train)
    save_figure("fig1")


# ---------- Figure 3 helpers ----------

def draw_roc_panel(ax, preds):
    """ROC curves of both models."""
    cns.rocplot(data=preds, true_label_col="y_true", pred_prob_cols=["LR", "XGB"], ax=ax)
    rename_legend(ax)
    restyle_xgb(ax, dashed=True)
    set_unit_axis(ax, "False positive rate", "True positive rate")


def draw_pr_panel(ax, preds):
    """Precision-recall curves of both models, with the no-skill (prevalence) line."""
    cns.precisionrecallplot(data=preds, true_label_col="y_true", pred_prob_cols=["LR", "XGB"], ax=ax)
    rename_legend(ax)
    restyle_xgb(ax, dashed=True)
    set_unit_axis(ax, "Recall", "Precision")


def draw_calibration_panel(ax, preds):
    """Calibration curves with the Brier score in the legend."""
    cns.calibrationplot(
        data=preds, true_label_col="y_true", pred_prob_cols=["LR", "XGB"],
        n_bins=10, strategy="quantile", ax=ax,
    )
    rename_legend(ax)
    restyle_xgb(ax, dashed=True, markersize=4)
    set_unit_axis(ax, "Predicted probability", "Observed churn rate")


def draw_fold_delta_panel(ax):
    """Per-fold improvement of XGB over LR (tuned models), one dot per fold, mean marked."""
    deltas = read_table("rq1_fold_deltas")
    deltas = deltas[deltas["pair"] == "tuned"]
    names = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "log_loss": "Log-loss", "brier": "Brier"}
    deltas = deltas[deltas["metric"].isin(names)].copy()
    deltas["Metric"] = deltas["metric"].map(names)

    np.random.seed(cfg.SEED)
    cns.stripplot(
        data=deltas, x="Metric", y="delta", order=list(names.values()),
        showmeans=True, showmedian=False, size=3, color=cfg.COLOR_DELTA, ax=ax,
    )
    ax.axhline(0, color="0.5", linewidth=0.6, linestyle="--")
    set_unit_axis(ax, "", DELTA_LABEL)


def make_fig3(preds, name):
    """Fig 3: a ROC, b PR, c calibration (from 10-fold OOF), d per-fold deltas."""
    mp = new_figure()
    ax = mp.panel("a", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_roc_panel(ax, preds)
    ax = mp.panel("b", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_pr_panel(ax, preds)
    ax = mp.panel("c", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_calibration_panel(ax, preds)
    ax = mp.panel("d", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_fold_delta_panel(ax)
    save_figure(name)


# ---------- Figure 4 helpers ----------

def draw_threshold_panel(ax):
    """Precision, recall and F1 against the decision threshold (10-fold OOF), both models."""
    sweep = read_table("threshold_sweep")
    sweep = sweep[sweep["source"] == "oof"]
    colors = {"LR": cfg.COLOR_LR, "XGB": cfg.COLOR_XGB}
    styles = {"precision": "-", "recall": "--", "f1": ":"}

    for model in ["LR", "XGB"]:
        part = sweep[sweep["model"] == model]
        for metric, style in styles.items():
            ax.plot(part["threshold"], part[metric], color=colors[model], linestyle=style, linewidth=1)

    # legend entries: colour = model, line style = metric
    for model, label in [("LR", LABEL_LR), ("XGB", LABEL_XGB)]:
        ax.plot([], [], color=colors[model], linewidth=1, label=label)
    for metric, label in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]:
        ax.plot([], [], color="0.3", linestyle=styles[metric], linewidth=1, label=label)

    # above 0.8 almost nothing is flagged and precision is undefined/noisy, so the axis stops there
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=1.0)
    set_unit_axis(ax, "Threshold", "Score")


def draw_topk_delta_panel(ax):
    """Improvement in recall (XGB - LR) against k%, mean and +-1 SD band over 10 folds."""
    folds = read_table("topk_sweep_oof_folds")

    summary = folds.groupby("k_percent")["delta_recall"].agg(["mean", "std"]).reset_index()
    ax.fill_between(summary["k_percent"], summary["mean"] - summary["std"], summary["mean"] + summary["std"],
                    color=cfg.COLOR_DELTA, alpha=0.2, linewidth=0, label="Mean ± 1 SD")
    ax.plot(summary["k_percent"], summary["mean"], color=cfg.COLOR_DELTA, linewidth=1,
            label="Mean")
    ax.axhline(0, color="0.5", linewidth=0.6, linestyle="--")
    for k in cfg.TOPK_TABLE:
        ax.axvline(k * 100, color="0.7", linewidth=0.5, linestyle=":")
    ax.set_xlim(5, 50)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    set_unit_axis(ax, "Customers contacted (%)", "Δ recall (XGBoost − LR)")


def draw_confusion_panel(ax, counts, model_name, vmax):
    """One confusion matrix from table counts; rows = true class, columns = flagged or not."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")

    for row in range(2):
        for col in range(2):
            value = matrix[row, col]
            text_color = "white" if value > vmax * 0.5 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=text_color)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Not flagged", "Flagged"])
    ax.set_yticklabels(["Stayed", "Churned"])
    ax.set_title(model_name)
    set_unit_axis(ax, "Decision", "Actual")
    return image


CM_W_MM = 62  # confusion matrices are 2 x 2, so a small panel is enough
CM_H_MM = 28


def make_fig4():
    """Fig 4: a metrics vs threshold, b recall improvement vs k, c confusion matrices."""
    confusion = read_table("confusion_top20_test").set_index("model")
    vmax = int(confusion[["tp", "fp", "fn", "tn"]].to_numpy().max())

    mp = new_figure()
    ax = mp.panel("a", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_threshold_panel(ax)
    ax = mp.panel("b", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_topk_delta_panel(ax)
    ax = mp.panel("c", width=CM_W_MM, height=CM_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_confusion_panel(ax, confusion.loc["LR"], LABEL_LR, vmax)
    ax = mp.panel(" ", width=CM_W_MM, height=CM_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_confusion_panel(ax, confusion.loc["XGB"], LABEL_XGB, vmax)
    save_figure("fig4")


# ---------- Figure 5 helpers ----------

def top_features_union(importance, n_top):
    """Features that are in the top n_top of at least one model, sorted by the larger mean drop."""
    top = importance.sort_values("mean_drop", ascending=False).groupby("model").head(n_top)
    features = set(top["feature"])
    rows = importance[importance["feature"].isin(features)]
    order = rows.groupby("feature")["mean_drop"].max().sort_values(ascending=False)
    return list(order.index), rows


def draw_importance_panel(ax):
    """Permutation importance (drop in PR-AUC, mean +- SD over repeats), top 10 per model."""
    importance = read_table("permutation_importance")
    importance["lower"] = importance["mean_drop"] - importance["sd_drop"]
    importance["upper"] = importance["mean_drop"] + importance["sd_drop"]
    order, rows = top_features_union(importance, 10)
    rows = rows.assign(Model=rows["model"].map({"LR": LABEL_LR, "XGB": LABEL_XGB}),
                       feature=rows["feature"].map(FEATURE_NAMES))
    order = [FEATURE_NAMES[f] for f in order]

    cns.forestplot(
        data=rows, label="feature", estimate="mean_drop", lower="lower", upper="upper",
        hue="Model", order=order, reference=0, add_pvalue=False, ax=ax,
    )
    restyle_xgb(ax)
    for line in ax.lines:  # forestplot draws its reference line in red; use grey instead
        if matplotlib.colors.to_hex(line.get_color()) == "#ff0000":
            line.set_color("0.5")
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title(None)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Drop in PR-AUC")


def draw_tenure_fit_panel(ax):
    """Observed churn rate and mean predicted probability per tenure bin (test set)."""
    fit = read_table("tenure_fit")
    x = np.arange(len(fit))

    ax.plot(x, fit["observed_churn_rate"], color=cfg.COLOR_OBSERVED, marker="o", markersize=3, linewidth=1, label="Observed rate")
    ax.plot(x, fit["mean_pred_LR"], color=cfg.COLOR_LR, marker="s", markersize=3, linewidth=1, label=LABEL_LR)
    ax.plot(x, fit["mean_pred_XGB"], color=cfg.COLOR_XGB, marker="^", markersize=3, linewidth=1, linestyle="--", label=LABEL_XGB)

    ax.set_xticks(x)
    ax.set_xticklabels(fit["tenure_group"])
    ax.set_ylim(0, 0.65)
    ax.legend(loc="upper right", frameon=False)
    set_unit_axis(ax, "Tenure (months)", "Churn rate (observed or predicted)")


def make_fig5():
    """Fig 5: a permutation importance, b churn versus tenure."""
    mp = new_figure()
    ax = mp.panel("a", width=PANEL_W_MM, height=70, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_importance_panel(ax)
    ax = mp.panel("b", width=PANEL_W_MM, height=70, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_tenure_fit_panel(ax)
    save_figure("fig5")


# ---------- Main ----------

# 1. Style
setup_style()

# 2. Figure 1 (train only)
make_fig1()

# 3. Figure 3 (10-fold OOF)
make_fig3(oof_predictions(), "fig3")

# 4. Figure 4
make_fig4()

# 5. Figure 5
make_fig5()
