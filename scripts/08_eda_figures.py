"""Step 08: exploratory data analysis (TRAIN only) and the paper's Figure 1.

Reads:  data/raw/*.csv (data profile only), data/processed/train.csv and test.csv (data profile only)
Writes: results/tables/data_profile.csv, eda_churn_by_category.csv, eda_churn_by_tenure.csv, eda_summary.csv,
        figures/fig1.pdf (vector, paper) and figures/fig1.png (slides)
All EDA statistics and the figure use the training set only; the test set is only counted in the data profile.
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
from scipy.stats import gaussian_kde, norm

import config as cfg
from src import preprocess

PANEL_W_MM = 69  # axes width of one panel (2 x 2 layout); label and tick space is added around it
PANEL_H_MM = 38
BOTTOM_MARGIN_PT = 30  # room under each panel for the x-axis label
CONFIDENCE = 0.95  # Wilson interval level
TENURE_BIN_WIDTH = 3  # months per tenure bin
TENURE_MAX = 72  # last tenure value in the data (last bin includes it)
N_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORY_ORDER = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "PaymentMethod": None,  # None = keep the order of first appearance sorted by name
}
BAR_ERR_LW = 0.6  # error-bar line width (pt)
KDE_POINTS = 200  # evaluation points of the density curve
HANDLE_LENGTH = 2.8  # legend line length (font units) so dashed lines read as dashed
KDE_BANDWIDTH = 0.6  # kde smoothing multiplier on the default bandwidth (keeps the curve smooth but not flat)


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


def set_unit_axis(ax, xlabel, ylabel):
    """Set axis labels."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def write_table(df, name):
    """Write one tidy CSV to results/tables (full precision)."""
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.TABLE_DIR / f"{name}.csv", index=False)


def wilson_interval(churners, n):
    """95% Wilson score interval for a proportion (works for arrays)."""
    z = norm.ppf(1 - (1 - CONFIDENCE) / 2)
    churners = np.asarray(churners, dtype=float)
    n = np.asarray(n, dtype=float)
    p = churners / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def rate_table(group_sizes, group_churners):
    """Turn counts into n, churners, rate and Wilson limits."""
    table = pd.DataFrame({"n": group_sizes, "churners": group_churners})
    table["rate"] = table["churners"] / table["n"]
    table["ci_low"], table["ci_high"] = wilson_interval(table["churners"], table["n"])
    return table


# ---------- Statistics ----------

def data_profile():
    """Counts that describe the raw data, the cleaning and the split."""
    raw = preprocess.load_raw()
    cleaned = preprocess.clean(raw)
    train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
    test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")

    blank = raw["TotalCharges"].str.strip() == ""
    n_blank = int(blank.sum())
    n_missing_total = int(raw.isna().sum().sum()) + int((raw.astype(str).apply(lambda c: c.str.strip()) == "").sum().sum())
    predictors = [c for c in raw.columns if c not in (cfg.ID_COL, cfg.TARGET)]

    items = {
        "n_customers": len(raw),
        "n_columns_raw": raw.shape[1],
        "n_predictors": len(predictors),
        "n_numeric_predictors": len(N_NUMERIC),
        "n_categorical_predictors": len(predictors) - len(N_NUMERIC),
        "n_blank_total_charges": n_blank,
        "n_blank_total_charges_tenure0": int((blank & (raw["tenure"] == 0)).sum()),
        "n_blank_total_charges_churned": int((blank & (raw[cfg.TARGET] == "Yes")).sum()),
        "n_missing_other": n_missing_total - n_blank,  # every other missing or blank cell
        "n_exact_duplicate_rows_without_id": int(cleaned.duplicated().sum()),  # rows equal to an earlier row
        "churners_all": int(cleaned[cfg.TARGET].sum()),
        "churn_rate_all": cleaned[cfg.TARGET].mean(),
        "n_train": len(train),
        "churners_train": int(train[cfg.TARGET].sum()),
        "churn_rate_train": train[cfg.TARGET].mean(),
        "n_test": len(test),
        "churners_test": int(test[cfg.TARGET].sum()),
        "churn_rate_test": test[cfg.TARGET].mean(),
        # Test rows whose 19 predictor values all equal some training row (a limitation, not removed)
        "n_test_rows_matching_a_train_row": int(
            test.drop(columns=[cfg.TARGET]).merge(
                train.drop(columns=[cfg.TARGET]).drop_duplicates(), how="inner").shape[0]),
    }
    return pd.DataFrame({"item": list(items), "value": pd.Series(list(items.values()), dtype=object)})


def churn_by_category(train):
    """Churn rate with Wilson interval for Contract, InternetService, PaymentMethod (train)."""
    parts = []
    for column, order in CATEGORY_ORDER.items():
        grouped = train.groupby(column)[cfg.TARGET].agg(n="size", churners="sum")
        table = rate_table(grouped["n"], grouped["churners"])
        table = table.loc[order] if order else table.sort_index()
        table.insert(0, "category", table.index)
        table.insert(0, "column", column)
        parts.append(table.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True)


def tenure_bins():
    """3-month bins 0-2, 3-5, ..., 69-72 (the last bin also holds tenure 72)."""
    lows = list(range(0, TENURE_MAX, TENURE_BIN_WIDTH))
    highs = [low + TENURE_BIN_WIDTH - 1 for low in lows]
    highs[-1] = TENURE_MAX
    return lows, highs


def churn_by_tenure(train):
    """Churn rate with Wilson interval per tenure bin (train)."""
    lows, highs = tenure_bins()
    rows = []
    for low, high in zip(lows, highs):
        part = train[(train["tenure"] >= low) & (train["tenure"] <= high)]
        rows.append({"bin_label": f"{low}-{high}", "bin_low": low, "bin_high": high,
                     "midpoint": (low + high) / 2, "n": len(part), "churners": int(part[cfg.TARGET].sum())})
    table = pd.DataFrame(rows)
    table["rate"] = table["churners"] / table["n"]
    table["ci_low"], table["ci_high"] = wilson_interval(table["churners"], table["n"])
    return table


def eda_summary(train):
    """A few numbers quoted in the paper text (train)."""
    churned = train[train[cfg.TARGET] == 1]
    stayed = train[train[cfg.TARGET] == 0]
    items = {"churn_rate_train": train[cfg.TARGET].mean(),
             "median_tenure_churned": churned["tenure"].median(),
             "median_tenure_stayed": stayed["tenure"].median()}
    for service in ["DSL", "Fiber optic", "No"]:
        part = train[train["InternetService"] == service]
        items[f"mean_monthly_charges_{service.replace(' ', '_').lower()}"] = part["MonthlyCharges"].mean()
    items["pearson_r_tenure_totalcharges"] = train["tenure"].corr(train["TotalCharges"])
    for name, group in [("churned", churned), ("stayed", stayed)]:
        items[f"monthly_charges_median_{name}"] = group["MonthlyCharges"].median()
        items[f"monthly_charges_q1_{name}"] = group["MonthlyCharges"].quantile(0.25)
        items[f"monthly_charges_q3_{name}"] = group["MonthlyCharges"].quantile(0.75)
        # shape of the two-peaked density in Fig. 1d: low-charge peak (< 30) and high-charge mass (>= 70)
        items[f"monthly_charges_share_below_30_{name}"] = (group["MonthlyCharges"] < 30).mean()
        items[f"monthly_charges_share_70_plus_{name}"] = (group["MonthlyCharges"] >= 70).mean()
    return pd.DataFrame({"item": list(items), "value": pd.Series(list(items.values()), dtype=object)})


# ---------- Figure 1 helpers ----------

def draw_bars_panel(ax, table, column, overall, ylabel):
    """Horizontal churn-rate bars with Wilson error bars and the overall rate as a dashed line."""
    part = table[table["column"] == column].reset_index(drop=True)
    category = part["category"].replace({"No": "No internet"})
    part["label"] = category + "\n(n = " + part["n"].map("{:,}".format) + ")"

    part_pct = part.assign(rate=part["rate"] * 100, ci_low=part["ci_low"] * 100, ci_high=part["ci_high"] * 100)  # percent for display
    cns.barplot(data=part_pct, x="rate", y="label", order=list(part["label"]), color=cfg.COLOR_CHURN, ax=ax)
    for bar in ax.patches:  # exact palette colour, no transparency
        bar.set_facecolor(cfg.COLOR_CHURN)
        bar.set_alpha(1)
    ax.errorbar(part_pct["rate"], np.arange(len(part)),
                xerr=[part_pct["rate"] - part_pct["ci_low"], part_pct["ci_high"] - part_pct["rate"]],
                fmt="none", ecolor="black", elinewidth=BAR_ERR_LW, capsize=1.5, capthick=BAR_ERR_LW)
    ax.axvline(overall * 100, color="black", linestyle="--", linewidth=0.7, label=f"Overall {overall * 100:.1f}%")
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=HANDLE_LENGTH)  # above the axes, never over bars
    set_unit_axis(ax, "Churn rate (%)", ylabel)


def draw_tenure_panel(ax, by_tenure, overall):
    """Churn rate per tenure bin: line, markers and shaded Wilson band."""
    x = by_tenure["midpoint"]
    ax.fill_between(x, by_tenure["ci_low"] * 100, by_tenure["ci_high"] * 100, color=cfg.COLOR_CHURN, alpha=0.25, linewidth=0)
    ax.plot(x, by_tenure["rate"] * 100, color=cfg.COLOR_CHURN, marker="o", markersize=2.5, linewidth=1)
    ax.axhline(overall * 100, color="black", linestyle="--", linewidth=0.7, label=f"Overall {overall * 100:.1f}%")
    ax.set_xlim(0, TENURE_MAX)
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", frameon=False, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Tenure (months)", "Churn rate (%)")


def draw_charges_panel(ax, train):
    """Monthly-charges density, each group normalised on its own (churned dashed, stayed solid)."""
    data = train[["MonthlyCharges", cfg.TARGET]].copy()
    data["Group"] = data[cfg.TARGET].map({1: "Churned", 0: "Stayed"})
    grid = np.linspace(data["MonthlyCharges"].min(), data["MonthlyCharges"].max(), KDE_POINTS)  # density only inside the data range
    for group, color, style in [("Stayed", cfg.COLOR_STAYED, "-"), ("Churned", cfg.COLOR_CHURN, "--")]:
        values = data.loc[data["Group"] == group, "MonthlyCharges"]
        density = gaussian_kde(values, bw_method=gaussian_kde(values).factor * KDE_BANDWIDTH)(grid)  # integrates to 1 per group
        ax.plot(grid, density, color=color, linestyle=style, linewidth=1, label=group)
    ax.set_ylim(0, None)
    ax.legend(loc="upper center", frameon=False, handlelength=HANDLE_LENGTH)
    set_unit_axis(ax, "Monthly charges", "Density")


def make_fig1(train, by_category, by_tenure):
    """Fig 1: a contract, b internet service, c churn vs tenure, d monthly charges (TRAIN only)."""
    overall = train[cfg.TARGET].mean()
    mp = new_figure()
    ax = mp.panel("a", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_bars_panel(ax, by_category, "Contract", overall, "Contract")
    ax = mp.panel("b", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_bars_panel(ax, by_category, "InternetService", overall, "Internet service")
    ax = mp.panel("c", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_tenure_panel(ax, by_tenure, overall)
    ax = mp.panel("d", width=PANEL_W_MM, height=PANEL_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_charges_panel(ax, train)
    save_figure("fig1")


# ---------- Main ----------

# 1. Style
setup_style()

# 2. Statistics (train only, except the data profile)
train_data = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
category_table = churn_by_category(train_data)
tenure_table = churn_by_tenure(train_data)
write_table(data_profile(), "data_profile")
write_table(category_table, "eda_churn_by_category")
write_table(tenure_table, "eda_churn_by_tenure")
write_table(eda_summary(train_data), "eda_summary")

# 3. Figure 1 (reads the tenure table back so the figure matches the saved CSV)
make_fig1(train_data, category_table, pd.read_csv(cfg.TABLE_DIR / "eda_churn_by_tenure.csv"))
