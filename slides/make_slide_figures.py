"""Generate minimalist academic figures for the 15-slide defence deck.

Reads ONLY config.py, results/tables/*.csv, and data/processed/train.csv.
Saves vector PDFs and 300-DPI PNGs into slides/figures/.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import config as cfg

OUT_DIR = Path(__file__).resolve().parent / "figures"
KDE_BANDWIDTH = 0.6
KDE_POINTS = 200
XGB_DASH = (0, (4.5, 2.0))
GRID_COLOR = "#E5E7EB"
MUTED_TEXT = "#5A6577"

FEATURE_LABELS = {
    "InternetService": "Internet service",
    "tenure": "Tenure",
    "MonthlyCharges": "Monthly charges",
    "Contract": "Contract",
    "StreamingMovies": "Streaming movies",
    "StreamingTV": "Streaming TV",
    "TotalCharges": "Total charges",
}


def setup_style():
    """Configure minimalist academic typography and clean spines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#13293D",
        "axes.labelsize": 11.5,
        "axes.labelcolor": "#1F2937",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "legend.fontsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_fig(fig, stem):
    """Save vector PDF and 300-DPI PNG."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def make_s4_eda_segments():
    """Slide 4: Churn rate by Contract and Internet service (train set)."""
    cat = pd.read_csv(cfg.TABLE_DIR / "eda_churn_by_category.csv")
    summary = pd.read_csv(cfg.TABLE_DIR / "eda_summary.csv").set_index("item")["value"]
    overall = float(summary["churn_rate_train"]) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.subplots_adjust(wspace=0.32)

    panels = [
        (axes[0], "Contract", "(a) By contract type",
         {"Month-to-month": "Month-to-month", "One year": "One year", "Two year": "Two year"}),
        (axes[1], "InternetService", "(b) By internet service",
         {"Fiber optic": "Fiber optic", "DSL": "DSL", "No": "No internet"}),
    ]

    for ax, col, title, label_map in panels:
        part = cat[cat["column"] == col].copy().reset_index(drop=True)
        rates = part["rate"].to_numpy() * 100.0
        err_low = rates - part["ci_low"].to_numpy() * 100.0
        err_high = part["ci_high"].to_numpy() * 100.0 - rates
        y = np.arange(len(part))

        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.barh(y, rates, height=0.54, color=cfg.COLOR_CHURN, edgecolor="none", zorder=2)
        ax.errorbar(
            rates, y, xerr=[err_low, err_high],
            fmt="none", ecolor="#111111", elinewidth=1.6, capsize=3.5, capthick=1.4, zorder=3
        )
        ax.axvline(
            overall, color="#1F2937", linestyle="--", linewidth=1.6,
            label=f"Overall {overall:.1f}%", zorder=4
        )

        for yi, r, ch in zip(y, rates, part["ci_high"].to_numpy() * 100.0):
            ax.text(
                ch + 1.1, yi, f"{r:.1f}%",
                va="center", ha="left", fontsize=10.5, fontweight="bold", color="#1F2937",
                zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )

        ylabels = [
            f"{label_map.get(c, c)}\n(n = {int(n):,})"
            for c, n in zip(part["category"], part["n"])
        ]
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels)
        ax.invert_yaxis()
        ax.set_xlim(0, 56)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Churn rate (%)")
        ax.set_title(title, loc="left", pad=10)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none")

    save_fig(fig, "s4_eda_segments")


def make_s5_eda_tenure_charges():
    """Slide 5: Churn rate by 3-month tenure bin and monthly charges KDE."""
    tenure = pd.read_csv(cfg.TABLE_DIR / "eda_churn_by_tenure.csv")
    summary = pd.read_csv(cfg.TABLE_DIR / "eda_summary.csv").set_index("item")["value"]
    train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")

    overall = float(summary["churn_rate_train"]) * 100.0
    med_stayed = float(summary["monthly_charges_median_stayed"])
    med_churned = float(summary["monthly_charges_median_churned"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.subplots_adjust(wspace=0.28)

    # (a) Tenure curve + shaded Wilson band (no arrow callouts)
    x = tenure["midpoint"].to_numpy()
    rate = tenure["rate"].to_numpy() * 100.0
    ci_low = tenure["ci_low"].to_numpy() * 100.0
    ci_high = tenure["ci_high"].to_numpy() * 100.0

    ax1.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax1.fill_between(x, ci_low, ci_high, color=cfg.COLOR_CHURN, alpha=0.20, linewidth=0, zorder=1)
    ax1.plot(
        x, rate, color=cfg.COLOR_CHURN, linewidth=2.2, marker="o",
        markersize=5.0, markeredgecolor="white", markeredgewidth=0.6, zorder=3
    )
    ax1.axhline(
        overall, color="#1F2937", linestyle="--", linewidth=1.5,
        label=f"Overall {overall:.1f}%", zorder=2
    )
    ax1.set_xlim(0, 73)
    ax1.set_ylim(0, 66)
    ax1.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax1.set_xlabel("Tenure (months)")
    ax1.set_ylabel("Churn rate (%)")
    ax1.set_title("(a) Churn rate by 3-month tenure group", loc="left", pad=10)
    ax1.legend(loc="upper right", frameon=False)

    # (b) Monthly charges KDE with clean minimal median top labels
    vals_col = train["MonthlyCharges"].to_numpy()
    grid = np.linspace(vals_col.min(), vals_col.max(), KDE_POINTS)
    stayed_vals = train.loc[train[cfg.TARGET] == 0, "MonthlyCharges"].to_numpy()
    churned_vals = train.loc[train[cfg.TARGET] == 1, "MonthlyCharges"].to_numpy()

    kde_stayed = gaussian_kde(stayed_vals, bw_method=gaussian_kde(stayed_vals).factor * KDE_BANDWIDTH)(grid)
    kde_churned = gaussian_kde(churned_vals, bw_method=gaussian_kde(churned_vals).factor * KDE_BANDWIDTH)(grid)

    ax2.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax2.plot(grid, kde_stayed, color=cfg.COLOR_STAYED, linestyle="-", linewidth=2.2, label="Stayed", zorder=3)
    ax2.plot(grid, kde_churned, color=cfg.COLOR_CHURN, linestyle="--", linewidth=2.2, label="Churned", zorder=4)

    ymax = max(kde_stayed.max(), kde_churned.max())
    ax2.plot([med_stayed, med_stayed], [0, ymax * 1.03], color="#6B7280", linestyle=":", linewidth=1.6, zorder=2)
    ax2.plot([med_churned, med_churned], [0, ymax * 1.03], color=cfg.COLOR_CHURN, linestyle=":", linewidth=1.6, zorder=2)

    ax2.text(med_stayed - 1.2, ymax * 0.88, f"Median {med_stayed:.2f}", ha="right", va="bottom",
             fontsize=10.0, fontweight="bold", color="#555555")
    ax2.text(med_churned + 1.2, ymax * 1.04, f"Median {med_churned:.2f}", ha="left", va="bottom",
             fontsize=10.0, fontweight="bold", color="#9A3B73")

    ax2.set_ylim(0, ymax * 1.22)
    ax2.set_xlim(vals_col.min() - 2, vals_col.max() + 2)
    ax2.set_xlabel("Monthly charges")
    ax2.set_ylabel("Density")
    ax2.set_title("(b) Monthly charges distribution", loc="left", pad=10)
    ax2.legend(loc="upper left", frameon=False, handlelength=2.6)

    save_fig(fig, "s5_eda_tenure_charges")


def make_s6_eda_heatmaps():
    """Slide 6: Interaction heatmaps from train.csv (matching 00_eda.ipynb Cells 24-25)."""
    train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv").copy()

    # Heatmap (a): InternetService x Contract
    inet_order = ["Fiber optic", "DSL", "No"]
    inet_labels = ["Fiber optic", "DSL", "No internet"]
    cont_order = ["Month-to-month", "One year", "Two year"]

    rate_a = (
        train.pivot_table(index="InternetService", columns="Contract", values=cfg.TARGET, aggfunc="mean")
        .loc[inet_order, cont_order] * 100.0
    )

    # Heatmap (b): Contract x tenure bins
    tenure_labels = ["0\u20136", "7\u201312", "13\u201324", "25\u201348", "49\u201372"]
    train["tenure_bin"] = pd.cut(train["tenure"], [-1, 6, 12, 24, 48, 72], labels=tenure_labels)
    rate_b = (
        train.pivot_table(index="Contract", columns="tenure_bin", values=cfg.TARGET, aggfunc="mean", observed=False)
        .loc[cont_order, tenure_labels] * 100.0
    )
    count_b = (
        train.pivot_table(index="Contract", columns="tenure_bin", values=cfg.TARGET, aggfunc="size", observed=False)
        .loc[cont_order, tenure_labels]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.subplots_adjust(wspace=0.46, right=0.89)

    im1 = ax1.imshow(rate_a.to_numpy(), cmap="Oranges", vmin=0, vmax=65, aspect="auto")
    for r in range(rate_a.shape[0]):
        for c in range(rate_a.shape[1]):
            val = rate_a.iloc[r, c]
            fg = "white" if val > 38 else "#111111"
            ax1.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=11, fontweight="bold", color=fg)
    ax1.set_xticks(range(len(cont_order)))
    ax1.set_xticklabels(["Month-to-\nmonth", "One year", "Two year"])
    ax1.set_yticks(range(len(inet_labels)))
    ax1.set_yticklabels(inet_labels)
    ax1.set_xlabel("Contract")
    ax1.set_title("(a) Internet service \u00d7 contract", loc="left", pad=10)

    im2 = ax2.imshow(rate_b.to_numpy(), cmap="Oranges", vmin=0, vmax=65, aspect="auto")
    for r in range(rate_b.shape[0]):
        for c in range(rate_b.shape[1]):
            val = rate_b.iloc[r, c]
            n_cell = int(count_b.iloc[r, c])
            fg = "white" if val > 38 else "#111111"
            star = "*" if n_cell <= 30 else ""
            ax2.text(c, r, f"{val:.1f}%{star}", ha="center", va="center", fontsize=11, fontweight="bold", color=fg)
    ax2.set_xticks(range(len(tenure_labels)))
    ax2.set_xticklabels(tenure_labels)
    ax2.set_yticks(range(len(cont_order)))
    ax2.set_yticklabels(["Month-to-month", "One year", "Two year"])
    ax2.set_xlabel("Tenure (months)")
    ax2.set_title("(b) Contract \u00d7 tenure (months)", loc="left", pad=10)
    ax2.text(1.0, -0.22, "*n \u2264 30", transform=ax2.transAxes, ha="right", va="top",
             fontsize=9.5, color=MUTED_TEXT)

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#9CA3AF")
            spine.set_linewidth(0.8)

    cbar_ax = fig.add_axes([0.91, 0.14, 0.018, 0.72])
    cbar = fig.colorbar(im2, cax=cbar_ax)
    cbar.set_label("Churn rate (%)", fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    save_fig(fig, "s6_eda_heatmaps")


def make_s8_models_mechanism():
    """Slide 8: Conceptual schematic comparing smooth LR curve vs. depth-1 XGB step curve."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    fig.subplots_adjust(wspace=0.28)

    x = np.linspace(0, 1, 300)
    # Smooth logistic curve (illustrative)
    y_lr = 1.0 / (1.0 + np.exp(-(1.3 - 3.4 * x)))

    # Illustrative sum of depth-1 step functions across single predictor
    y_xgb = np.where(x < 0.22, 0.78, np.where(x < 0.48, 0.48, np.where(x < 0.76, 0.26, 0.11)))

    for ax in (ax1, ax2):
        ax.grid(color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0.1, 0.5, 0.9])
        ax.set_xticklabels(["Low", "Medium", "High"])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel("Single numeric predictor (illustrative)")

    ax1.plot(x, y_lr, color=cfg.COLOR_LR, linestyle="-", linewidth=2.5, zorder=3)
    ax1.text(0.96, 0.88, "one weighted sum \u2192 S-curve", ha="right", va="top",
             fontsize=10.5, color="#374151", transform=ax1.transAxes)
    ax1.set_ylabel("Predicted churn risk")
    ax1.set_title("(a) Logistic regression (1 setting)", loc="left", pad=10)

    ax2.step(x, y_xgb, where="post", color=cfg.COLOR_XGB, linestyle=XGB_DASH, linewidth=2.5, zorder=3)
    ax2.text(0.96, 0.88, "sum of 379 one-split trees\n(no feature interactions)", ha="right", va="top",
             fontsize=10.5, color="#374151", transform=ax2.transAxes)
    ax2.set_title("(b) XGBoost (6 settings, 379 depth-1 trees)", loc="left", pad=10)

    save_fig(fig, "s8_models_mechanism")


def make_s10_rq1_results():
    """Slide 10: Cumulative gains (10-fold CV) and CV vs. test difference (PR-AUC & ROC-AUC)."""
    gains = pd.read_csv(cfg.TABLE_DIR / "gains_curve.csv")
    gains = gains[gains["source"] == "oof"].sort_values("k_percent")
    deltas = pd.read_csv(cfg.TABLE_DIR / "rq1_fold_deltas.csv")
    deltas = deltas[deltas["pair"] == "tuned"]
    summary = pd.read_csv(cfg.TABLE_DIR / "rq1_delta_summary.csv")
    summary = summary[summary["pair"] == "tuned"].set_index("metric")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.subplots_adjust(wspace=0.28)

    # (a) Cumulative gains
    xk = gains["k_percent"].to_numpy()
    ax1.grid(color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax1.plot([0, 100], [0, 100], color="#9CA3AF", linestyle=":", linewidth=1.5, label="Random", zorder=1)
    ax1.plot(xk, gains["captured_LR"].to_numpy() * 100.0, color=cfg.COLOR_LR,
             linestyle="-", linewidth=2.3, label="Logistic regression", zorder=3)
    ax1.plot(xk, gains["captured_XGB"].to_numpy() * 100.0, color=cfg.COLOR_XGB,
             linestyle=XGB_DASH, linewidth=2.3, label="XGBoost", zorder=4)
    ax1.axvline(20, color="#6B7280", linestyle=":", linewidth=1.3, zorder=2)

    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("Customers contacted (%)")
    ax1.set_ylabel("Churners captured (%)")
    ax1.set_title("(a) Cumulative gains (10-fold CV)", loc="left", pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    o1 = [l1.index(n) for n in ["Logistic regression", "XGBoost", "Random"]]
    ax1.legend([h1[i] for i in o1], [l1[i] for i in o1], loc="lower right", frameon=True,
               facecolor="white", edgecolor="none", handlelength=2.6)

    # (b) Difference dumbbell: PR-AUC and ROC-AUC only
    metrics = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]
    x_positions = [0.0, 1.0]
    rng = np.random.default_rng(cfg.SEED)
    offset = 0.16

    ax2.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax2.axhline(0, color="#6B7280", linewidth=1.2, linestyle="--", zorder=1)

    for idx, ((metric, _), xpos) in enumerate(zip(metrics, x_positions)):
        folds = deltas[deltas["metric"] == metric]["delta"].to_numpy()
        mean = folds.mean()
        sd = folds.std(ddof=1)
        test_delta = float(summary.loc[metric, "test_delta"])

        jitter = xpos + rng.uniform(-0.10, 0.10, size=len(folds)) - 0.12
        ax2.plot(jitter, folds, "o", color="0.62", markersize=5.5, markeredgewidth=0,
                 zorder=2, label="Fold" if idx == 0 else None)
        ax2.plot([xpos, xpos + offset], [mean, test_delta], color="0.55", linewidth=1.2, zorder=3)
        ax2.errorbar(xpos, mean, yerr=sd, fmt="o", color="black", markersize=6.5,
                     capsize=3.5, elinewidth=1.8, capthick=1.5, zorder=4,
                     label="Fold mean \u00b1 1 SD" if idx == 0 else None)
        ax2.plot(xpos + offset, test_delta, "D", markerfacecolor="white", markeredgecolor="black",
                 markersize=7.0, markeredgewidth=1.5, zorder=5,
                 label="Test set" if idx == 0 else None)
        if metric == "pr_auc":
            ax2.text(xpos + offset + 0.06, test_delta, f"{test_delta:+.4f}",
                     va="center", ha="left", fontsize=10.5, fontweight="bold", color="#1F2937")

    ax2.set_xticks(x_positions)
    ax2.set_xticklabels([lbl for _, lbl in metrics])
    ax2.set_xlim(-0.45, 1.55)
    ax2.set_ylim(-0.013, 0.047)
    ax2.set_ylabel("Difference (XGBoost \u2212 LR)")
    ax2.set_title("(b) Difference: XGBoost minus LR (CV vs. test)", loc="left", pad=10)
    h2, l2 = ax2.get_legend_handles_labels()
    o2 = [l2.index(n) for n in ["Fold", "Fold mean \u00b1 1 SD", "Test set"]]
    ax2.legend([h2[i] for i in o2], [l2[i] for i in o2], loc="upper right",
               frameon=True, facecolor="white", edgecolor="#E5E7EB")

    save_fig(fig, "s10_rq1_results")


def make_s11_rq2_budget_sweep():
    """Slide 11: Recall difference across contact budgets 5% to 50% (10-fold CV)."""
    sweep = pd.read_csv(cfg.TABLE_DIR / "topk_sweep_oof_summary.csv").sort_values("k_percent")

    k = sweep["k_percent"].to_numpy()
    mean = sweep["mean_delta_recall"].to_numpy()
    low = sweep["band_low"].to_numpy()
    high = sweep["band_high"].to_numpy()

    fig, ax = plt.subplots(figsize=(10.6, 4.1))
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.fill_between(k, low, high, color=cfg.COLOR_DELTA, alpha=0.18, linewidth=0, label="Mean \u00b1 1 SD", zorder=1)
    ax.plot(k, mean, color=cfg.COLOR_DELTA, linewidth=2.2, label="Mean", zorder=3)
    ax.axhline(0, color="#6B7280", linestyle="--", linewidth=1.3, zorder=2)

    for guide in [10, 20, 30]:
        ax.axvline(guide, color="#9CA3AF", linestyle=":", linewidth=1.2, zorder=2)

    pos_band = sweep[sweep["band_low"] > 0]
    for _, row in pos_band.iterrows():
        kp = row["k_percent"]
        md = row["mean_delta_recall"]
        ax.plot(kp, md, "o", color="black", markersize=7.0, zorder=5)
        ax.annotate(
            f"k = {int(kp)}% (band > 0)",
            xy=(kp, md), xytext=(kp + 3.0, 0.032),
            fontsize=10.5, fontweight="bold", color="#1F2937", ha="left", va="center",
            arrowprops={"arrowstyle": "-", "color": "#4B5563", "linewidth": 1.0, "shrinkB": 4},
        )

    ax.set_xlim(5, 50)
    ax.set_ylim(-0.026, 0.038)
    ax.set_xticks([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    ax.set_xlabel("Customers contacted (%)")
    ax.set_ylabel("\u0394 Recall (XGBoost \u2212 LR)")
    ax.set_title("Recall difference across contact budgets (10-fold CV)", loc="left", pad=10)
    ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=2.4)

    save_fig(fig, "s11_rq2_budget_sweep")


def make_s12_confusion_top20():
    """Slide 12: Test-set confusion matrices at Top 20% budget."""
    cm = pd.read_csv(cfg.TABLE_DIR / "confusion_top20_test.csv").set_index("model")
    vmax = int(cm[["tp", "fp", "fn", "tn"]].to_numpy().max())

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    fig.subplots_adjust(wspace=0.28)

    configs = [
        (axes[0], "LR", "(a) Logistic regression (Top 20%)", cfg.COLOR_LR, "-"),
        (axes[1], "XGB", "(b) XGBoost (Top 20%)", cfg.COLOR_XGB, XGB_DASH),
    ]
    sublabels = np.array([["TN", "FP"], ["FN", "TP"]])

    for ax, key, title, border_color, border_ls in configs:
        row = cm.loc[key]
        mat = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        ax.imshow(mat, cmap="Greys", vmin=0, vmax=vmax, aspect="auto")

        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                fg = "white" if val > vmax * 0.55 else "#111111"
                ax.text(c, r - 0.08, f"{val:,}", ha="center", va="center",
                        fontsize=16, fontweight="bold", color=fg)
                ax.text(c, r + 0.24, sublabels[r, c], ha="center", va="center",
                        fontsize=10.5, fontweight="bold", color=fg, alpha=0.85)

        rect = Rectangle(
            (0.525, 0.525), 0.95, 0.95,
            fill=False, edgecolor=border_color, linestyle=border_ls, linewidth=2.6, zorder=5
        )
        ax.add_patch(rect)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not flagged", "Flagged"])
        ax.set_yticklabels(["Stayed", "Churned"])
        ax.set_xlabel("Decision")
        ax.set_ylabel("Actual")
        ax.set_title(title, loc="left", pad=8)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#6B7280")
            spine.set_linewidth(0.9)

    save_fig(fig, "s12_confusion_top20")


def make_s13_drivers_tenure():
    """Slide 13: Top 7 predictor importance and observed vs. predicted churn by tenure."""
    imp = pd.read_csv(cfg.TABLE_DIR / "permutation_importance.csv")
    fit = pd.read_csv(cfg.TABLE_DIR / "tenure_fit.csv")

    top_order = (
        imp.groupby("feature")["mean_drop"].max().sort_values(ascending=False).head(7).index.tolist()
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.subplots_adjust(wspace=0.30)

    # (a) Permutation importance (top 7 union)
    y = np.arange(len(top_order))
    lr_sub = imp[imp["model"] == "LR"].set_index("feature").loc[top_order]
    xgb_sub = imp[imp["model"] == "XGB"].set_index("feature").loc[top_order]

    ax1.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax1.axvline(0, color="#9CA3AF", linestyle="--", linewidth=1.2, zorder=1)
    ax1.errorbar(
        lr_sub["mean_drop"], y - 0.14, xerr=lr_sub["sd_drop"],
        fmt="s", color=cfg.COLOR_LR, markersize=6.5, elinewidth=1.6, capsize=3,
        label="Logistic regression", zorder=3
    )
    ax1.errorbar(
        xgb_sub["mean_drop"], y + 0.14, xerr=xgb_sub["sd_drop"],
        fmt="^", color=cfg.COLOR_XGB, markersize=7.0, elinewidth=1.6, capsize=3,
        label="XGBoost", zorder=4
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([FEATURE_LABELS[f] for f in top_order])
    ax1.invert_yaxis()
    ax1.set_xlim(-0.02, 0.36)
    ax1.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax1.set_xlabel("Drop in PR-AUC")
    ax1.set_title("(a) Top predictor importance (test PR-AUC drop)", loc="left", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none")

    # (b) Observed vs. predicted churn by tenure
    xg = np.arange(len(fit))
    ax2.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax2.plot(xg, fit["observed_churn_rate"] * 100.0, color=cfg.COLOR_OBSERVED,
             marker="o", markersize=6.5, linewidth=2.2, label="Observed", zorder=4)
    ax2.plot(xg, fit["mean_pred_LR"] * 100.0, color=cfg.COLOR_LR,
             marker="s", markersize=6.5, linewidth=2.2, linestyle="-", label="Logistic regression", zorder=3)
    ax2.plot(xg, fit["mean_pred_XGB"] * 100.0, color=cfg.COLOR_XGB,
             marker="^", markersize=7.0, linewidth=2.2, linestyle=XGB_DASH, label="XGBoost", zorder=5)

    ax2.set_xticks(xg)
    ax2.set_xticklabels([str(g).replace("-", "\u2013") for g in fit["tenure_group"]])
    ax2.set_ylim(0, 65)
    ax2.set_xlabel("Tenure group (months)")
    ax2.set_ylabel("Churn rate (%)")
    ax2.set_title("(b) Observed vs. predicted churn by tenure (test)", loc="left", pad=10)
    ax2.legend(loc="upper right", frameon=False, handlelength=2.6)

    save_fig(fig, "s13_drivers_tenure")


def main():
    setup_style()
    make_s4_eda_segments()
    make_s5_eda_tenure_charges()
    make_s6_eda_heatmaps()
    make_s8_models_mechanism()
    make_s10_rq1_results()
    make_s11_rq2_budget_sweep()
    make_s12_confusion_top20()
    make_s13_drivers_tenure()


if __name__ == "__main__":
    main()
