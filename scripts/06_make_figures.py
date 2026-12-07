"""Step 06: draw files fig3, fig4, fig5 (paper Fig. 2, 3, 4) from saved files only (no model is fitted here).

Reads:  results/predictions/oof_train.csv, results/tables/*.csv
Writes: figures/figN.pdf (vector, paper) and figures/figN.png (slides)
fig1 (paper Fig. 1) is drawn by scripts/08_*.py; there is no technique diagram in the paper.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import cnsplots as cns

import config as cfg

PANEL_W_MM = cfg.FIG_TWO_COL_MM / 2 - 22  # axes width of a 2-column panel (label and tick space is added)
PANEL_H_MM = 45
BOTTOM_MARGIN_PT = 30  # room under each panel for the x-axis label
LABEL_LR = "Logistic regression"
LABEL_XGB = "XGBoost"
DELTA_LABEL = "Difference (> 0: XGBoost better)"
HANDLE_LENGTH = 2.8  # legend line length (font units) so dashed lines read as dashed
XGB_DASH = (0, (4, 1.5))
THRESHOLD_AXIS_MAX = 0.8  # right edge of the threshold panel (paper Fig. 3a)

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


# ---------- Figure 3 helpers ----------

def draw_gains_panel(ax):
    """Cumulative gains (10-fold OOF): share of churners captured when the top k% is contacted."""
    gains = read_table("gains_curve")
    gains = gains[gains["source"] == "oof"]
    x = gains["k_percent"]

    ax.plot([0, 100], [0, 100], color="0.5", linestyle=":", linewidth=1, label="Random")
    ax.plot(x, gains["captured_LR"] * 100, color=cfg.COLOR_LR, linewidth=1, label=LABEL_LR)
    ax.plot(x, gains["captured_XGB"] * 100, color=cfg.COLOR_XGB, linewidth=1, linestyle=XGB_DASH, label=LABEL_XGB)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(n) for n in [LABEL_LR, LABEL_XGB, "Random"]]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower right", frameon=False,
              handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Customers contacted (%)", "Churners captured (%)")


def draw_pr_panel(ax, preds):
    """Precision-recall curves of both models, with the no-skill (prevalence) line."""
    cns.precisionrecallplot(data=preds, true_label_col="y_true", pred_prob_cols=["LR", "XGB"], ax=ax)
    rename_legend(ax)
    restyle_xgb(ax, dashed=True)
    old = ax.get_legend()
    handles, labels = list(old.legend_handles), [t.get_text() for t in old.get_texts()]
    prevalence = preds["y_true"].mean()
    for line in ax.lines:  # cnsplots' black dashed no-skill line -> grey dotted, as "Random" in panel a
        if line.get_linestyle() == "--" and matplotlib.colors.to_hex(line.get_color()) == "#000000":
            line.set_color("0.5")
            line.set_linestyle(":")
    handles[2] = Line2D([], [], color="0.5", linestyle=":", linewidth=0.8)
    labels[2] = f"No skill {prevalence:.3f}"
    ax.legend(handles, labels, loc=old._loc, frameon=False, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Recall", "Precision")


def draw_calibration_panel(ax, preds):
    """Calibration curves with the Brier score in the legend."""
    cns.calibrationplot(
        data=preds, true_label_col="y_true", pred_prob_cols=["LR", "XGB"],
        n_bins=10, strategy="quantile", ax=ax,
    )
    briers = [t.get_text().split("Brier=")[1].rstrip(")") for t in ax.get_legend().get_texts()]
    restyle_xgb(ax, dashed=True, markersize=4)
    ax.lines[2].set_color("0.5")  # cnsplots' diagonal (black dashed) -> grey dotted
    ax.lines[2].set_linestyle(":")
    for line, marker in zip(ax.lines[:2], ["s", "^"]):
        line.set_marker(marker)
    handles = [
        Line2D([], [], color=cfg.COLOR_LR, linestyle="-", marker="s", markersize=4, linewidth=1),
        Line2D([], [], color=cfg.COLOR_XGB, linestyle=XGB_DASH, marker="^", markersize=4, linewidth=1),
        Line2D([], [], color="0.5", linestyle=":", linewidth=0.8),
    ]
    labels = [f"{LABEL_LR} (Brier {briers[0]})", f"{LABEL_XGB} (Brier {briers[1]})", "Perfect calibration"]
    ax.legend(handles, labels, loc="upper left", frameon=False, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Predicted probability", "Observed churn rate")


def draw_fold_delta_panel(ax):
    """CV-vs-test dumbbell of the XGB-minus-LR gain (tuned models): fold dots, fold mean +- 1 SD, test value."""
    deltas = read_table("rq1_fold_deltas")
    deltas = deltas[deltas["pair"] == "tuned"]
    summary = read_table("rq1_delta_summary")
    summary = summary[summary["pair"] == "tuned"].set_index("metric")
    names = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "log_loss": "Log-loss", "brier": "Brier"}
    offset = 0.16  # test marker sits slightly right of the fold mean

    rng = np.random.default_rng(cfg.SEED)
    for i, metric in enumerate(names):
        folds = deltas[deltas["metric"] == metric]["delta"].to_numpy()
        mean, sd = folds.mean(), folds.std(ddof=1)
        test_delta = summary.loc[metric, "test_delta"]
        jitter = i + rng.uniform(-0.12, 0.12, size=len(folds)) - 0.12
        ax.plot(jitter, folds, "o", color="0.6", markersize=2.5, markeredgewidth=0, zorder=2,
                label="Fold" if i == 0 else None)
        ax.plot([i, i + offset], [mean, test_delta], color="0.6", linewidth=0.5, zorder=3)
        ax.errorbar(i, mean, yerr=sd, fmt="o", color="black", markersize=3.5, capsize=2, elinewidth=0.8,
                    zorder=4, label="Fold mean ± 1 SD" if i == 0 else None)
        ax.plot(i + offset, test_delta, "D", markerfacecolor="white", markeredgecolor="black", markersize=4,
                markeredgewidth=0.8, zorder=5, label="Test set" if i == 0 else None)

    ax.axhline(0, color="0.5", linewidth=0.6, linestyle="--", zorder=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(list(names.values()))
    ax.set_xlim(-0.6, len(names) - 0.4)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(n) for n in ["Fold", "Fold mean ± 1 SD", "Test set"]]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=1.0, handletextpad=0.6,
              markerscale=1.0)
    set_unit_axis(ax, "", DELTA_LABEL)


def make_fig3(preds, name):
    """File fig3 = paper Fig. 2: a cumulative gains, b PR, c calibration (10-fold OOF), d CV-vs-test difference."""
    mp = new_figure()
    ax = mp.panel("a", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_gains_panel(ax)
    ax = mp.panel("b", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_pr_panel(ax, preds)
    ax = mp.panel("c", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_calibration_panel(ax, preds)
    ax = mp.panel("d", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_fold_delta_panel(ax)
    save_figure(name)


# ---------- Figure 4 helpers ----------

def draw_threshold_panel(ax):
    """Precision and recall against the decision threshold (10-fold OOF), both models."""
    sweep = read_table("threshold_sweep")
    sweep = sweep[sweep["source"] == "oof"]
    colors = {"LR": cfg.COLOR_LR, "XGB": cfg.COLOR_XGB}
    styles = {"LR": "-", "XGB": XGB_DASH}
    markers = {"precision": "o", "recall": "x"}  # circle vs cross: distinct in greyscale
    # sweep thresholds are on a 0.01 grid, so every 10th point is a multiple of 0.1
    thresholds = np.round(np.arange(0, 0.81, 0.1), 2)

    for model in ["LR", "XGB"]:
        part = sweep[(sweep["model"] == model) & (sweep["threshold"] <= THRESHOLD_AXIS_MAX + 1e-9)].sort_values("threshold")
        every = [i for i, t in enumerate(np.round(part["threshold"].to_numpy(), 2)) if t in thresholds]
        for metric, marker in markers.items():
            ax.plot(part["threshold"], part[metric], color=colors[model], linestyle=styles[model], linewidth=1,
                    marker=marker, markersize=3.5 if marker == "o" else 4, markeredgewidth=0.9 if marker == "x" else 0.6,
                    markerfacecolor="none" if marker == "o" else colors[model], markevery=every, clip_on=False)

    # legend entries: line = model, grey marker = metric
    handles = [Line2D([], [], color=colors["LR"], linestyle="-", linewidth=1),
               Line2D([], [], color=colors["XGB"], linestyle=XGB_DASH, linewidth=1),
               Line2D([], [], color="0.3", linestyle="none", marker="o", markersize=3.5, markerfacecolor="none",
                      markeredgewidth=0.6),
               Line2D([], [], color="0.3", linestyle="none", marker="x", markersize=4, markeredgewidth=0.9)]
    labels = [LABEL_LR, LABEL_XGB, "Precision", "Recall"]

    # above 0.8 few customers are flagged and precision jumps between 0 and 1 (tiny counts), so the axis stops there
    ax.set_xlim(0, THRESHOLD_AXIS_MAX)
    ax.set_ylim(0, 1)
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              columnspacing=1.0, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Threshold", "Precision or recall")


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
        ax.axvline(k * 100, color="0.5", linewidth=0.6, linestyle=":")
    # the one budget whose +-1 SD band lies entirely above 0 (read from the saved summary, not hard-coded)
    band = read_table("topk_sweep_oof_summary")
    band = band[band["band_low"] > 0]
    for _, row in band.iterrows():
        ax.plot(row["k_percent"], row["mean_delta_recall"], "o", color="black", markersize=3, zorder=5)
        ymax = ax.get_ylim()[1]  # label sits in the empty space above the band, joined by a thin leader
        ax.annotate("band > 0", (row["k_percent"], row["mean_delta_recall"]),
                    xytext=(row["k_percent"] - 11, ymax - 0.18 * (ymax - ax.get_ylim()[0]) * 0.1),
                    ha="center", va="center", fontsize=cfg.FIG_TICK_PT,
                    arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 0.5, "shrinkA": 1, "shrinkB": 2})
    ax.set_xlim(5, 50)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Customers contacted (%)", "Δ recall (XGBoost −\nlogistic regression)")


def draw_confusion_panel(ax, counts, model_name, vmax):
    """One confusion matrix from table counts; rows = true class, columns = flagged or not."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    image = ax.imshow(matrix, cmap="Greys", vmin=0, vmax=vmax, aspect="auto")

    for row in range(2):
        for col in range(2):
            value = matrix[row, col]
            text_color = "white" if value > vmax * 0.55 else "black"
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
    """File fig4 = paper Fig. 3: a precision and recall vs threshold, b recall difference vs k, c confusion matrices."""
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
    for line in ax.lines:  # XGBoost data markers: triangles (LR keeps squares)
        if line.get_marker() == "s" and matplotlib.colors.to_hex(line.get_color()) == cfg.COLOR_XGB.lower():
            line.set_marker("^")
    for line in ax.lines:  # zero line below the markers
        if line.get_linestyle() in ("--", "dashed") and matplotlib.colors.to_hex(line.get_color()) == "#808080":
            line.set_zorder(0.5)
    handles = [Line2D([], [], color=cfg.COLOR_LR, linestyle="none", marker="s", markersize=3),
               Line2D([], [], color=cfg.COLOR_XGB, linestyle="none", marker="^", markersize=3)]
    ax.legend(handles, [LABEL_LR, LABEL_XGB], frameon=False, handlelength=HANDLE_LENGTH, handletextpad=1.0,
              loc=ax.get_legend()._loc)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Drop in PR-AUC")


def draw_tenure_fit_panel(ax):
    """Observed churn rate and mean predicted probability per tenure bin (test set)."""
    fit = read_table("tenure_fit")
    x = np.arange(len(fit))

    ax.plot(x, fit["observed_churn_rate"], color=cfg.COLOR_OBSERVED, marker="o", markersize=3, linewidth=1, label="Observed rate")
    ax.plot(x, fit["mean_pred_LR"], color=cfg.COLOR_LR, marker="s", markersize=3, linewidth=1, label=LABEL_LR)
    ax.plot(x, fit["mean_pred_XGB"], color=cfg.COLOR_XGB, marker="^", markersize=3, linewidth=1, linestyle=XGB_DASH, label=LABEL_XGB)

    ax.set_xticks(x)
    ax.set_xticklabels([str(g).replace("-", "–") for g in fit["tenure_group"]])
    ax.set_ylim(0, 0.65)
    ax.legend(loc="upper right", frameon=False, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Tenure (months)", "Churn rate (observed or predicted)")


def make_fig5():
    """File fig5 = paper Fig. 4: a permutation importance, b churn versus tenure."""
    mp = new_figure()
    ax = mp.panel("a", width=PANEL_W_MM, height=70, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_importance_panel(ax)
    ax = mp.panel("b", width=PANEL_W_MM, height=70, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_tenure_fit_panel(ax)
    save_figure("fig5")


# ---------- Main ----------

# 1. Style
setup_style()

# 2. Figure 3 (10-fold OOF)
make_fig3(oof_predictions(), "fig3")

# 3. Figure 4
make_fig4()

# 4. Figure 5
make_fig5()
