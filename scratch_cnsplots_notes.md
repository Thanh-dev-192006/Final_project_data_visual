# cnsplots 0.8.0 cookbook (smoke-tested, fake data)

Run with `.venv/Scripts/python`. Every snippet below was executed; PDF + PNG outputs were non-empty.
Smoke script: `C:\Users\GIGABYTE\AppData\Local\Temp\claude\4901c40b82a0857a\59a2ba5e-4a77-4c0e-9efa-11aa951fea30\scratchpad\cns_smoke\smoke.py`

## 0. Setup (do this once, before any figure)

```python
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")                      # headless
import matplotlib.pyplot as plt
import cnsplots as cns

cns.settings.font_sans_serif = ("Arial", "Helvetica", "DejaVu Sans")  # Arial exists on this Windows box
cns.settings.palette_qual = "OkabeIto"     # IMPORTANT, see pitfall 1
cns.settings.title_fontsize = 7            # drives axis labels + titles + panel labels (default 8)
cns.settings.legend_fontsize = 6           # drives tick labels + legend text (default 7)
```

Settings facts (verified): `pdf_fonttype` = 42 (editable text, good), `savefig_dpi` = 288, `figure_dpi` = 144.
There is no separate tick/label size setting: label size = `title_fontsize`, tick+legend size = `legend_fontsize`.
Okabe-Ito order: `#e69f00` (orange), `#56b4e9` (sky blue), `#009e73` (green), ... Model 1 = orange, model 2 = blue.
`cns.get_palette_colors([0,1], "OkabeIto")` returns the hex list.

Single figure: `cns.figure(89, 70, color_cycle="OkabeIto", unit="mm")` then plot call, then `cns.savefig("x.pdf")`.
`cns.savefig` crops tight by default (output narrower than canvas); pass `bbox_inches=None` to keep exact canvas size.
Format is taken from the extension (.pdf, .png both worked).

## Pitfalls

1. `cns.figure(color_cycle="OkabeIto")` is NOT inherited by `multipanel` panels. Panels use `settings.palette_qual`
   (default "Ecotyper1", red/blue). Fix: set `cns.settings.palette_qual = "OkabeIto"` (done in section 0) or pass
   `mp.panel(..., color_cycle="OkabeIto")`. Verified: both give `#e69f00`, `#56b4e9`.
2. Legends overlap bars/lines in small panels (barplot hue legend, calibration/ROC legends at 30 mm width).
   `ax.legend_.set_loc(...)` only moves it. `cns.take_legend_out(ax=ax)` ran without error (not visually checked).
3. Fonts: Arial found by matplotlib (no missing-font warning, ran with `-W error::UserWarning`). Fallback tuple is safe.
4. `forestplot` with `data=` needs `label=, estimate=, lower=, upper=` (absolute bounds, not +/- error). Pass
   `add_pvalue=False` if no p-values, else it tries to draw a p-value panel. Default red dashed reference line colour.
5. `mp.panel(...)` label "a" lower case is kept as given. Omit label for auto A, B, C (upper case).
6. Multipanel width: `multipanel(max_width=89, unit="mm")` fixes canvas width; panel `width` is the AXES area only,
   label/tick space is added on top, so panels must be narrower than max_width/ncols or they wrap to a new row.
   Used `width=(max_width/2)-22` mm for two columns: 89 mm gave canvas 89.0 x 81.7 mm, 183 mm gave 183.0 x 81.7 mm.
7. Many plots draw "Recall/Precision" etc. axis names themselves; override with `ax.set_xlabel(...)` afterwards.

## rocplot  (WORKED)

Data: wide DataFrame, one row per sample: true label column (0/1) + one probability column per model.

```python
df = pd.DataFrame({"y": y, "LR": p_lr, "XGB": p_xgb})
ax = cns.rocplot(data=df, true_label_col="y", pred_prob_cols=["LR", "XGB"])
# optional: ci_show=True (bootstrap band), pairs="all" (DeLong test), p_adjust="holm"
```
Legend auto-labels "LR (AUC=0.86)". Results: `cns.get_roc_results(ax)`. Two models on one axes = list in `pred_prob_cols`.

## precisionrecallplot  (WORKED)

```python
ax = cns.precisionrecallplot(data=df, true_label_col="y", pred_prob_cols=["LR", "XGB"])
```
Same shape as rocplot. Legend "LR (AP=0.87)" plus dashed prevalence line. `cns.get_precision_recall_results(ax)`.

## calibrationplot  (WORKED)

```python
ax = cns.calibrationplot(data=df, true_label_col="y", pred_prob_cols=["LR", "XGB"],
                         n_bins=8, strategy="quantile")   # strategy: "uniform" (default) | "quantile"
```
Same wide shape. Legend shows Brier score (`brier_show=False` to hide). `cns.get_calibration_results(ax)`.

## confusionplot  (WORKED)

Data: long, one row per sample, with true and predicted class columns (hard labels, so threshold first).

```python
dc = df.assign(pred=(df["XGB"] > 0.5).astype(int))
ax = cns.confusionplot(data=dc, x="y", y="pred")     # annot=True, cmap="Blues"
```
One model per axes (one panel per model). Optional `x_order`, `y_order`, `positive_x`, `positive_y`.
Which of x/y is rows vs columns was not inspected visually; check `out_conf.png` before use.

## lineplot  (WORKED, shaded band built in)

Data: LONG form, one row per observation; repeated rows per (x, hue) are aggregated.

```python
dl = pd.DataFrame({"n": ..., "score": ..., "model": ...})      # model = "LR" / "XGB"
ax = cns.lineplot(data=dl, x="n", y="score", hue="model", errorbar="sd")
# default errorbar=("ci", 95) bootstrap; err_style="band" (default) or "bars"
```
Verified output: two coloured lines (orange/blue) with translucent matching bands. It is seaborn.lineplot underneath;
extra kwargs pass through (`hue_order=["LR","XGB"]`, `markers=True`, `style="model"`).

## stripplot  (WORKED; per-fold deltas with mean)

Data: long, one row per fold per category.

```python
dd = pd.DataFrame({"metric": ["AUC"]*10 + ["PR-AUC"]*10, "delta": deltas})
ax = cns.stripplot(data=dd, x="metric", y="delta", showmeans=True, showmedian=False, size=3)
ax.axhline(0, color="0.5", lw=0.5, ls="--")      # zero line is not automatic
```
Mean shown as a hollow black circle. `hue="model"` splits points within a category. Vertical only (x categorical).

## forestplot  (WORKED; alternative for delta + CI)

Data: one row per effect, columns for label, estimate, absolute lower and upper CI bounds.

```python
d = pd.DataFrame({"name": ["AUC","F1"], "est": [.02,.01], "lo": [.01,-.01], "hi": [.03,.03]})
ax = cns.forestplot(data=d, label="name", estimate="est", lower="lo", upper="hi",
                    reference=0, add_pvalue=False, xlabel="Delta")
```
Works with `ax=` in a multipanel panel (verified). Optional `hue=` for 2 models (offset markers), `group=`, `order=`.
Good option for "mean delta with bootstrap/fold CI" (compute CI yourself).

## barplot  (WORKED; horizontal and vertical)

Data: LONG, one row per observation; bar height = mean per (category, hue). No error bars by default.

```python
db = pd.DataFrame({"metric": [...], "model": [...], "val": [...]})
# horizontal: numeric on x, category on y
ax = cns.barplot(data=db, x="val", y="metric", hue="model", hue_order=["LR", "XGB"])
# vertical: swap
ax = cns.barplot(data=db, x="metric", y="val", hue="model", hue_order=["LR", "XGB"])
```
Orientation is inferred from which axis is the string column. If you already have one pre-aggregated value per
(metric, model) it still works (mean of one value). Optional `add_tip=True` writes mean above each bar, `order=[...]`.
`errorbar` is not a named argument; pass seaborn kwargs via `**kwargs` if needed (not tested).

## scatterplot  (WORKED)

```python
ax = cns.scatterplot(data=ds, x="a", y="b", hue="g", hue_order=["LR", "XGB"], s=7)
```
Long form, one row per point.

## multipanel with panel labels a-d  (WORKED at 89 mm and 183 mm)

```python
mp = cns.multipanel(max_width=183, unit="mm")           # or 89
pw, ph = 183 / 2 - 22, 35                                # axes area, mm; 2 columns
ax = mp.panel("a", width=pw, height=ph, unit="mm")       # returns Axes; label drawn automatically
cns.rocplot(data=df, true_label_col="y", pred_prob_cols=["LR", "XGB"], ax=ax)
ax = mp.panel("b", width=pw, height=ph, unit="mm")
cns.precisionrecallplot(data=df, true_label_col="y", pred_prob_cols=["LR", "XGB"], ax=ax)
ax = mp.panel("c", width=pw, height=ph, unit="mm")
cns.calibrationplot(data=df, true_label_col="y", pred_prob_cols=["LR", "XGB"], ax=ax)
ax = mp.panel("d", width=pw, height=ph, unit="mm")
cns.barplot(data=db, x="val", y="metric", hue="model", ax=ax)
cns.savefig("fig.pdf")
cns.savefig("fig.png")
```
Panels flow left to right, wrap to next row when max_width is exceeded; `below="a"` stacks a panel under another.
Panel kwargs: `pad_left`, `pad_top` (label gap, pixels), `margin_*` (points), `color_cycle`, `unit`.
Outputs checked: 89 mm run, PNG 820 x 960 px at 288 dpi (tight crop, about 72 mm wide); 183 mm run, PNG 1886 x 960 px.
For exact 89/183 mm output files use `cns.savefig(path, bbox_inches=None)` (canvas is exact; not separately measured).
Standalone `cns.add_panel_label("a")` also exists for plain `cns.figure` axes.

## Results summary

| function | result |
|---|---|
| rocplot (incl. ci_show, pairs="all") | worked |
| precisionrecallplot | worked |
| calibrationplot | worked |
| confusionplot | worked |
| lineplot (band) | worked |
| stripplot (showmeans) | worked |
| forestplot | worked (also inside multipanel) |
| barplot horizontal and vertical, hue | worked |
| scatterplot | worked |
| multipanel 89 / 183 mm, labels a-d | worked |
| settings font + sizes | worked (Arial present) |
| savefig PDF + PNG | worked, all files non-empty |
