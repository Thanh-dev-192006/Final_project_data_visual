"""Step 06b: draw Figure 2 (concept figure) from saved tables only (no model is fitted here).

a) Flow diagram: three example customers -> the two models -> predicted probabilities.
b) Change in log-odds of churn against tenure for both models (other columns fixed).

Reads:  results/tables/tenure_logodds_shape.csv, fig2_example_customers.csv, model_structure.csv
Writes: figures/fig2.pdf (vector, paper) and figures/fig2.png (slides)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.text import Text
import pandas as pd
import cnsplots as cns

import config as cfg

MAX_HEIGHT_MM = 90
PANEL_A_W_MM = 115
PANEL_A_H_MM = 62
PANEL_B_W_MM = 45
PANEL_B_H_MM = 45
BOTTOM_MARGIN_PT = 30
PANEL_A_BOTTOM_MARGIN_PT = 2

# Light fills by role (data / learned model / output)
FILL_DATA = "#D6EFEA"
FILL_MODEL = "#E6E0F3"
FILL_OUTPUT = "#FBE3D3"

LINE_MM = 3.0  # distance between two text lines (6 pt text)
CARD_GAP_MM = 2.5
INPUT_X = (0.0, 35.0)
MODEL_X = (41.0, 83.0)
OUTPUT_X = (89.0, 115.0)
LR_Y = (42.0, 58.0)
XGB_Y = (9.0, 38.0)
SIGMOID = r"p = 1 / (1 + e$^{-z}$)"

placed_texts = []  # (text artist, box it must stay inside) for the overflow check


# ---------- Small helpers ----------

def setup_style():
    """Set fonts, font sizes and the Okabe-Ito palette once."""
    cns.settings.font_sans_serif = ("Arial", "Helvetica", "DejaVu Sans")
    cns.settings.palette_qual = cfg.FIG_PALETTE
    cns.settings.title_fontsize = cfg.FIG_LABEL_PT
    cns.settings.legend_fontsize = cfg.FIG_TICK_PT
    matplotlib.rcParams["mathtext.default"] = "regular"


def read_table(name):
    """Read one results table by name."""
    return pd.read_csv(cfg.TABLE_DIR / f"{name}.csv")


def read_structure():
    """model_structure.csv as a dict item -> value (numbers converted where possible)."""
    table = read_table("model_structure")
    values = {}
    for item, value in zip(table["item"], table["value"]):
        try:
            values[item] = float(value)
        except ValueError:
            values[item] = value
    return values


def put_text(ax, x, y, text, box, bold=False, ha="left", size=None):
    """Write one line of text (mm coordinates) and remember which box it must stay inside."""
    size = cfg.FIG_TICK_PT if size is None else size
    weight = "bold" if bold else "normal"
    artist = ax.text(x, y, text, ha=ha, va="center", fontsize=size, fontweight=weight, color="black")
    placed_texts.append((artist, box))
    return artist


def draw_box(ax, x_range, y_range, fill, edge, linewidth=0.6):
    """Rounded filled box in mm coordinates. Returns (x0, y0, x1, y1)."""
    x0, x1 = x_range
    y0, y1 = y_range
    patch = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                           facecolor=fill, edgecolor=edge, linewidth=linewidth)
    ax.add_patch(patch)
    return (x0, y0, x1, y1)


def draw_arrow(ax, start, end):
    """Dark grey arrow between two boxes."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6,
                                 color="0.3", linewidth=0.7, shrinkA=0, shrinkB=0))


def money(value):
    """Monthly charges as text such as $99.00 (the dollar sign is escaped for matplotlib)."""
    return "\\$" + f"{value:.2f}"


def signed(value):
    """Number with sign and 3 decimals, using a true minus sign (U+2212)."""
    return f"{value:+.3f}".replace("-", "−")


# ---------- Panel a: input and output boxes ----------

def input_cards(examples):
    """Three lines of text per example customer."""
    cards = []
    for _, row in examples.iterrows():
        cards.append([
            f"p{int(row['percentile'])} customer, test #{int(row['test_row'])}",
            f"tenure {int(row['tenure'])} mo, {row['Contract']}",
            f"{row['InternetService']}, {money(row['MonthlyCharges'])}/month",
        ])
    return cards


def output_cards(examples):
    """Three lines of text per example customer: both probabilities and the top-20% decision."""
    cards = []
    for _, row in examples.iterrows():
        lr_flag = "yes" if row["in_top20_LR"] == 1 else "no"
        xgb_flag = "yes" if row["in_top20_XGB"] == 1 else "no"
        cards.append([
            f"p{int(row['percentile'])} customer",
            f"LR {row['p_LR']:.3f}, top 20%: {lr_flag}",
            f"XGB {row['p_XGB']:.3f}, top 20%: {xgb_flag}",
        ])
    return cards


def draw_cards_box(cards, center_y, footnote=None):
    """Vertical range of a box holding the cards, centred on center_y."""
    n_lines = 3 * len(cards) + (1 if footnote else 0)
    height = n_lines * LINE_MM + (len(cards) - 1) * CARD_GAP_MM + 4.0
    y_range = (center_y - height / 2, center_y + height / 2)
    return y_range, height


def fill_cards(ax, box, cards, footnote):
    """Write the cards (first line bold) top-down inside the box."""
    x0, y0, x1, y1 = box
    y = y1 - 2.0 - LINE_MM / 2
    for card in cards:
        for i, line in enumerate(card):
            put_text(ax, x0 + 1.5, y, line, box, bold=(i == 0))
            y -= LINE_MM
        y -= CARD_GAP_MM
    if footnote:
        put_text(ax, x0 + 1.5, y + CARD_GAP_MM - 0.2, footnote, box)


def draw_data_or_output_box(ax, x_range, cards, fill, center_y, footnote=None):
    """Box plus text for the input or the output column. Returns the box."""
    y_range, _ = draw_cards_box(cards, center_y, footnote)
    box = draw_box(ax, x_range, y_range, fill, "0.4")
    fill_cards(ax, box, cards, footnote)
    return box


# ---------- Panel a: model boxes ----------

def draw_lr_box(ax, structure):
    """Logistic regression row: formula, real tenure weight, sigmoid."""
    box = draw_box(ax, MODEL_X, LR_Y, FILL_MODEL, cfg.COLOR_LR, linewidth=1.2)
    n_weights = int(structure["lr_n_weights"])
    weight = structure["lr_tenure_weight_per_month"]
    x = MODEL_X[0] + 1.5
    top = LR_Y[1] - 2.0 - LINE_MM / 2

    put_text(ax, x, top, "Logistic regression", box, bold=True)
    put_text(ax, x, top - LINE_MM, "z = b$_0$ + w$_1$x$_1$ + ... + w$_{" + str(n_weights) + "}$x$_{" + str(n_weights) + "}$"
             + f"  ({n_weights} weights)", box)
    put_text(ax, x, top - 2 * LINE_MM, f"tenure weight: {signed(weight)} per month", box)
    put_text(ax, x, top - 3 * LINE_MM, SIGMOID, box)
    return box


def stump_question(feature, threshold):
    """Plain-words split question, and whether 'yes' means the value is BELOW the threshold.

    One-hot columns such as Contract_Month-to-month (threshold 1) become 'Month-to-month contract?';
    value < 1 means the customer does NOT have that level, so 'yes' is the other branch.
    """
    column, separator, level = feature.partition("_")
    if separator and threshold == 1:
        return f"{level} {column.lower()}?", False
    return f"{feature} < {threshold:g}?", True


def draw_stump(ax, box, structure, center_x, node_y):
    """The real first XGBoost tree: one split and two leaf values (3 decimals)."""
    question, yes_is_less = stump_question(structure["xgb_first_tree_feature"], structure["xgb_first_tree_threshold"])
    leaf_less = structure["xgb_first_tree_leaf_if_less"]
    leaf_other = structure["xgb_first_tree_leaf_otherwise"]
    leaf_yes, leaf_no = (leaf_less, leaf_other) if yes_is_less else (leaf_other, leaf_less)
    leaf_y = node_y - 7.0

    node = put_text(ax, center_x, node_y, question, box, ha="center")
    node.set_bbox(dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.4", linewidth=0.5))
    left_x, right_x = center_x - 10.0, center_x + 10.0
    for end_x in (left_x, right_x):
        ax.plot([center_x, end_x], [node_y - 2.2, leaf_y + 1.8], color="0.4", linewidth=0.6)
    put_text(ax, left_x, leaf_y, f"no: {signed(leaf_no)}", box, ha="center")
    put_text(ax, right_x, leaf_y, f"yes: {signed(leaf_yes)}", box, ha="center")


def draw_xgb_box(ax, structure):
    """XGBoost row: sum of trees, the real first tree, sigmoid."""
    box = draw_box(ax, MODEL_X, XGB_Y, FILL_MODEL, cfg.COLOR_XGB, linewidth=1.2)
    n_trees = int(structure["xgb_n_trees"])
    x = MODEL_X[0] + 1.5
    top = XGB_Y[1] - 2.0 - LINE_MM / 2
    center_x = (MODEL_X[0] + MODEL_X[1]) / 2

    put_text(ax, x, top, f"XGBoost ({n_trees} trees, depth {int(structure['xgb_max_tree_depth'])})", box, bold=True)
    put_text(ax, x, top - LINE_MM, "z = base + tree$_1$(x) + ... + tree$_{" + str(n_trees) + "}$(x)", box)
    put_text(ax, x, top - 2 * LINE_MM - 0.5, "tree 1 (leaf values add to z):", box)
    draw_stump(ax, box, structure, center_x, top - 4 * LINE_MM)
    put_text(ax, x, XGB_Y[0] + 3.0, SIGMOID, box)
    return box


# ---------- Panel a: whole diagram ----------

def draw_headers(ax):
    """Column titles above the three boxes."""
    for x_range, text in [(INPUT_X, "Input"), (MODEL_X, "Learned model"), (OUTPUT_X, "Output")]:
        center = (x_range[0] + x_range[1]) / 2
        put_text(ax, center, PANEL_A_H_MM - 2.0, text, (x_range[0], 0, x_range[1], PANEL_A_H_MM),
                 bold=True, ha="center", size=cfg.FIG_LABEL_PT)


def draw_role_legend(ax):
    """Small legend: colour of the fill = role of the box; border colour = model."""
    items = [(FILL_DATA, "Data"), (FILL_MODEL, "Learned model"), (FILL_OUTPUT, "Output")]
    x = 0.0
    for fill, text in items:
        ax.add_patch(Rectangle((x, 1.0), 4.0, 2.4, facecolor=fill, edgecolor="0.4", linewidth=0.5))
        put_text(ax, x + 5.0, 2.2, text, (x + 5.0, 0, x + 28.0, 4.5))
        x += 28.0 if text != "Learned model" else 32.0
    ax.add_patch(Rectangle((x, 1.0), 4.0, 2.4, facecolor="white", edgecolor=cfg.COLOR_LR, linewidth=1.2))
    put_text(ax, x + 5.0, 2.2, "LR", (x + 5.0, 0, x + 12.0, 4.5))
    ax.add_patch(Rectangle((x + 12.0, 1.0), 4.0, 2.4, facecolor="white", edgecolor=cfg.COLOR_XGB, linewidth=1.2))
    put_text(ax, x + 17.0, 2.2, "XGBoost", (x + 17.0, 0, PANEL_A_W_MM, 4.5))


def draw_panel_a(ax, examples, structure):
    """Flow diagram: input cards -> two model rows -> output cards."""
    ax.set_xlim(0, PANEL_A_W_MM)
    ax.set_ylim(0, PANEL_A_H_MM)
    ax.axis("off")

    center_y = (LR_Y[1] + XGB_Y[0]) / 2
    draw_data_or_output_box(ax, INPUT_X, input_cards(examples), FILL_DATA, center_y)
    draw_lr_box(ax, structure)
    draw_xgb_box(ax, structure)
    draw_data_or_output_box(ax, OUTPUT_X, output_cards(examples), FILL_OUTPUT, center_y,
                            footnote="top 20% = contact budget")

    lr_mid = (LR_Y[0] + LR_Y[1]) / 2
    xgb_mid = (XGB_Y[0] + XGB_Y[1]) / 2
    draw_arrow(ax, (INPUT_X[1], lr_mid), (MODEL_X[0], lr_mid))
    draw_arrow(ax, (INPUT_X[1], xgb_mid), (MODEL_X[0], xgb_mid))
    draw_arrow(ax, (MODEL_X[1], lr_mid), (OUTPUT_X[0], lr_mid))
    draw_arrow(ax, (MODEL_X[1], xgb_mid), (OUTPUT_X[0], xgb_mid))
    draw_headers(ax)
    draw_role_legend(ax)


# ---------- Panel b: tenure curves ----------

def draw_panel_b(ax, shape):
    """Change in log-odds against tenure: LR is a straight line, XGBoost a staircase."""
    ax.axhline(0, color="0.6", linewidth=0.6)
    ax.plot(shape["tenure"], shape["LR"], color=cfg.COLOR_LR, linewidth=1, label="Logistic regression")
    ax.plot(shape["tenure"], shape["XGB"], color=cfg.COLOR_XGB, linewidth=1, drawstyle="steps-mid", label="XGBoost")
    ax.set_xlim(0, 72)
    ax.set_ylim(top=0.3)  # room above the zero line so the top tick label stays on the canvas
    ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax.legend(loc="lower left", frameon=False)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Change in log-odds of churn\n(vs. tenure 0, other features fixed)")


# ---------- Checks and saving ----------

def to_mm(value_in_inches):
    """Inches to millimetres."""
    return value_in_inches * 25.4


def visible_texts(fig):
    """All non-empty texts of the figure, except tick labels that are not drawn (axis off, or tick outside range)."""
    hidden = set()
    for ax in fig.axes:
        if not ax.axison:  # panel a has its axis switched off: its tick labels are not drawn
            for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
                hidden.update([tick.label1, tick.label2])
        low, high = sorted(ax.get_xlim())
        for tick in ax.xaxis.get_major_ticks():
            if not low <= tick.get_loc() <= high:
                hidden.update([tick.label1, tick.label2])
        low, high = sorted(ax.get_ylim())
        for tick in ax.yaxis.get_major_ticks():
            if not low <= tick.get_loc() <= high:
                hidden.update([tick.label1, tick.label2])
    return [t for t in fig.findobj(Text) if t.get_text().strip() != "" and t.get_visible() and t not in hidden]


def check_text_inside(fig, ax_a):
    """Fail if any text leaves the canvas, or leaves its own box, or overlaps another text in panel a."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for artist in visible_texts(fig):
        box = artist.get_window_extent(renderer)
        assert canvas.x0 - 0.5 <= box.x0 and box.x1 <= canvas.x1 + 0.5, f"Text outside canvas: {artist.get_text()!r} {box} vs {canvas}"
        assert canvas.y0 - 0.5 <= box.y0 and box.y1 <= canvas.y1 + 0.5, f"Text outside canvas: {artist.get_text()!r} {box} vs {canvas}"
    check_inside_boxes(ax_a, renderer)
    check_no_overlap(renderer)


def check_inside_boxes(ax_a, renderer):
    """Every panel-a text must lie inside the box it was written for (mm coordinates)."""
    to_data = ax_a.transData.inverted()
    for artist, (x0, y0, x1, y1) in placed_texts:
        bb = artist.get_window_extent(renderer)
        (left, bottom), (right, top) = to_data.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        label = artist.get_text()
        assert x0 - 0.05 <= left and right <= x1 + 0.05, f"Text wider than its box: {label} ({left:.1f}-{right:.1f} vs {x0}-{x1})"
        assert y0 - 0.05 <= bottom and top <= y1 + 0.05, f"Text taller than its box: {label}"


def check_no_overlap(renderer):
    """No two panel-a texts may overlap."""
    boxes = [(a.get_text(), a.get_window_extent(renderer)) for a, _ in placed_texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not boxes[i][1].overlaps(boxes[j][1]), f"Texts overlap: {boxes[i][0]} / {boxes[j][0]}"


def save_figure(name, ax_a):
    """Check sizes and text, then save figures/<name>.pdf and .png at the exact canvas size."""
    fig = plt.gcf()
    fig.canvas.draw()  # the layout may resize the canvas while drawing, so measure afterwards
    width_mm = to_mm(fig.get_figwidth())
    height_mm = to_mm(fig.get_figheight())
    assert width_mm <= cfg.FIG_TWO_COL_MM + 0.01, f"Figure too wide: {width_mm:.1f} mm"
    assert height_mm <= MAX_HEIGHT_MM, f"Figure too tall: {height_mm:.1f} mm"
    check_text_inside(fig, ax_a)

    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        cns.savefig(str(cfg.FIG_DIR / f"{name}.{ext}"), bbox_inches=None)
    print(f"saved {name}: {width_mm:.1f} x {height_mm:.1f} mm")
    plt.close("all")


def make_fig2():
    """Fig 2: a flow diagram of the two models, b effect of tenure."""
    examples = read_table("fig2_example_customers")
    shape = read_table("tenure_logodds_shape")
    structure = read_structure()

    mp = cns.multipanel(max_width=cfg.FIG_TWO_COL_MM, unit="mm")
    ax_a = mp.panel("a", width=PANEL_A_W_MM, height=PANEL_A_H_MM, unit="mm",
                    margin_bottom=PANEL_A_BOTTOM_MARGIN_PT, margin_right=0)
    draw_panel_a(ax_a, examples, structure)
    ax_b = mp.panel("b", width=PANEL_B_W_MM, height=PANEL_B_H_MM, unit="mm", margin_bottom=BOTTOM_MARGIN_PT)
    draw_panel_b(ax_b, shape)
    save_figure("fig2", ax_a)


# ---------- Main ----------

setup_style()
make_fig2()
