"""Build editable 16:9 PowerPoint presentation (slides/slides.pptx).

15-slide minimalist academic deck matching slides/slides.tex:
- Pure white canvas (#FFFFFF)
- Deep navy titles (#13293D), deep teal accents (#0D6E5C), slate prose (#4A5568)
- Thin horizontal rule & footer ("Telco churn prediction: LR vs. XGBoost" | "N / 15") on Slides 2-15
- Embedded speaker notes from slides/speaker_notes.md
- 300-DPI figures from slides/figures/*.png

Reads ONLY slides/speaker_notes.md and slides/figures/*.png.
"""
from pathlib import Path
import re

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SLIDES_DIR = Path(__file__).resolve().parent
FIG_DIR = SLIDES_DIR / "figures"
NOTES_PATH = SLIDES_DIR / "speaker_notes.md"
OUT_PPTX = SLIDES_DIR / "slides.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

# Minimalist academic palette (matches slides/slides.tex)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TITLE_NAVY = RGBColor(0x13, 0x29, 0x3D)
ACCENT_TEAL = RGBColor(0x0D, 0x6E, 0x5C)
PROSE_GRAY = RGBColor(0x4A, 0x55, 0x68)
FOOT_GRAY = RGBColor(0x5A, 0x65, 0x77)
MUTED_LINE = RGBColor(0xCB, 0xD5, 0xE1)

FONT_NAME = "Arial"
MARGIN_X = 0.67
CONTENT_W = 11.99


def parse_speaker_notes(path: Path) -> dict[int, str]:
    """Parse ## Slide N sections from speaker_notes.md."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"^##\s+Slide\s+(\d+)\b.*$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    notes: dict[int, str] = {}
    for i, m in enumerate(matches):
        slide_num = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        body = re.sub(r"\n?---\s*$", "", body).strip()
        notes[slide_num] = body
    return notes


def set_slide_notes(slide, text: str) -> None:
    """Write spoken script into the slide's notes pane."""
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def set_white_background(slide) -> None:
    """Force solid pure-white slide background."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_rect(slide, x, y, w, h, fill_color=None, line_color=None, line_pt=1.0):
    """Add sharp-corner rectangle."""
    shp = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def add_hline(slide, x, y, w, color=MUTED_LINE, width_pt=0.75):
    """Add crisp horizontal rule."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    return conn


def add_runs(p, segments, font_size=13, default_color=PROSE_GRAY, italic=False):
    """Populate a paragraph with styled (text, bold[, color[, italic]]) segments."""
    for seg in segments:
        txt = seg[0]
        bold = seg[1] if len(seg) > 1 else False
        col = seg[2] if len(seg) > 2 and seg[2] is not None else default_color
        it = seg[3] if len(seg) > 3 else italic
        run = p.add_run()
        run.text = txt
        run.font.name = FONT_NAME
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = it
        run.font.color.rgb = col


def add_textbox(slide, x, y, w, h, text="", font_size=13, bold=False, italic=False,
                color=PROSE_GRAY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
                line_spacing=1.18):
    """Add a single-paragraph textbox."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    if text:
        run = p.add_run()
        run.text = text
        run.font.name = FONT_NAME
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_rich_textbox(slide, x, y, w, h, paragraphs, font_size=12.5,
                     default_color=PROSE_GRAY, line_spacing=1.22,
                     space_after_pt=4, align=PP_ALIGN.LEFT):
    """Add textbox with multiple rich-formatted paragraphs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, segs in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)
        add_runs(p, segs, font_size=font_size, default_color=default_color)
    return tb


def add_bullet_list(slide, x, y, w, h, items, font_size=12.5, space_after_pt=8,
                    line_spacing=1.22, bullet_char="\u25b6  "):
    """Add bullet list with teal triangle markers."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, segs in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)
        r_bul = p.add_run()
        r_bul.text = bullet_char
        r_bul.font.name = FONT_NAME
        r_bul.font.size = Pt(max(font_size - 2.0, 9.5))
        r_bul.font.bold = True
        r_bul.font.color.rgb = ACCENT_TEAL
        add_runs(p, segs, font_size=font_size, default_color=PROSE_GRAY)
    return tb


def add_picture_fit(slide, img_path: Path, x, y, max_w, max_h):
    """Place PNG preserving exact pixel aspect ratio, centered inside (x, y, max_w, max_h)."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    cx = x + (max_w - w) / 2.0
    cy = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), Inches(w), Inches(h))


def add_header_and_footer(slide, title: str, slide_num: int, total_slides: int = 15,
                          title_size: float = 21.0) -> None:
    """Apply minimalist white canvas, bold navy title, and subtle footer."""
    set_white_background(slide)
    add_textbox(
        slide, MARGIN_X, 0.30, CONTENT_W, 0.90,
        text=title, font_size=title_size, bold=True, color=TITLE_NAVY,
        line_spacing=1.12,
    )
    add_hline(slide, MARGIN_X, 6.86, CONTENT_W, color=MUTED_LINE, width_pt=0.75)
    add_textbox(
        slide, MARGIN_X, 6.94, 8.0, 0.34,
        text="Telco churn prediction: LR vs. XGBoost",
        font_size=11.0, bold=False, color=FOOT_GRAY,
    )
    add_textbox(
        slide, MARGIN_X + CONTENT_W - 2.0, 6.94, 2.0, 0.34,
        text=f"{slide_num} / {total_slides}",
        font_size=11.0, bold=False, color=FOOT_GRAY, align=PP_ALIGN.RIGHT,
    )


def add_takeaway(slide, segments, y=5.72, h=0.98, font_size=12.5):
    """Place calm 1-2 line takeaway above footer rule."""
    add_rich_textbox(
        slide, MARGIN_X, y, CONTENT_W, h,
        paragraphs=[segments],
        font_size=font_size,
        default_color=PROSE_GRAY,
        line_spacing=1.24,
        space_after_pt=0,
    )


def add_figure_slide(prs, notes: dict[int, str], slide_num: int, title: str,
                     fig_name: str, takeaway_segs, subtitle: str | None = None):
    """Standard minimalist chart slide: title, optional teal eyebrow, figure, takeaway."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(slide, title, slide_num)

    # Check if title wraps to 2 lines (> ~52 chars at 21 pt across 12 in)
    two_line_title = len(title) > 54
    top_y = 1.24 if two_line_title else 1.02

    if subtitle:
        add_textbox(
            slide, MARGIN_X, top_y, CONTENT_W, 0.32,
            text=subtitle, font_size=12.5, bold=True, color=ACCENT_TEAL,
        )
        fig_y = top_y + 0.34
    else:
        fig_y = top_y + 0.06

    fig_max_h = 5.66 - fig_y
    add_picture_fit(slide, FIG_DIR / fig_name, MARGIN_X, fig_y, CONTENT_W, fig_max_h)
    add_takeaway(slide, takeaway_segs, y=5.76, h=0.95, font_size=12.5)
    set_slide_notes(slide, notes[slide_num])
    return slide


def build_deck() -> None:
    """Create all 15 slides and save to slides/slides.pptx."""
    notes = parse_speaker_notes(NOTES_PATH)
    missing = [i for i in range(1, 16) if i not in notes]
    if missing:
        raise ValueError(f"Missing speaker notes for slides: {missing}")

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: COVER
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_white_background(s1)
    add_textbox(
        s1, 0.92, 1.32, 11.4, 0.40,
        text="Research Through Data Visualisation",
        font_size=14.5, bold=True, color=ACCENT_TEAL,
    )
    add_textbox(
        s1, 0.92, 1.80, 11.6, 1.45,
        text="Logistic Regression Comes Close\nto XGBoost in Telecom Churn Prediction",
        font_size=28.0, bold=True, color=TITLE_NAVY, line_spacing=1.18,
    )
    add_hline(s1, 0.92, 3.38, 2.25, color=ACCENT_TEAL, width_pt=2.5)
    add_textbox(
        s1, 0.92, 3.74, 11.4, 0.40,
        text="[First name] [Last name]",
        font_size=15.0, bold=True, color=TITLE_NAVY,
    )
    add_rich_textbox(
        s1, 0.92, 4.18, 11.4, 1.40,
        paragraphs=[
            [("Faculty of Data Science and Artificial Intelligence", False)],
            [("National Economics University", False)],
            [("Repository: [GitHub / Repository Link]", False)],
        ],
        font_size=13.5, default_color=PROSE_GRAY, line_spacing=1.22, space_after_pt=4,
    )
    add_textbox(
        s1, 0.92, 6.60, 4.0, 0.38,
        text="07/12/2026",
        font_size=12.5, bold=False, color=FOOT_GRAY,
    )
    set_slide_notes(s1, notes[1])

    # ------------------------------------------------------------------
    # SLIDE 2: RESEARCH QUESTIONS
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s2,
        "Does a complex tree model beat a linear baseline under a real budget?",
        2,
    )
    add_rich_textbox(
        s2, MARGIN_X, 1.32, CONTENT_W, 1.05,
        paragraphs=[[
            ("Customer churn means subscribers cancelling their service. In our telecom dataset, ", False),
            ("26.5%", True, TITLE_NAVY),
            (" of customers churn. Because retention teams can call only a limited share of subscribers each month, models must rank the riskiest customers first.", False),
        ]],
        font_size=13.5, default_color=PROSE_GRAY, line_spacing=1.30,
    )
    add_hline(s2, MARGIN_X, 2.52, CONTENT_W, color=MUTED_LINE, width_pt=0.75)

    # RQ1
    add_textbox(s2, MARGIN_X, 2.86, 0.55, 0.50, text="1.", font_size=21.0, bold=True, color=ACCENT_TEAL)
    add_rich_textbox(
        s2, MARGIN_X + 0.55, 2.88, CONTENT_W - 0.55, 1.40,
        paragraphs=[
            [("RQ1 \u2014 Overall ranking and probability quality", True, TITLE_NAVY)],
            [("Across 10-fold cross-validation and a held-out test set, how much does XGBoost improve ranking quality (PR-AUC, ROC-AUC) over logistic regression?", False, PROSE_GRAY)],
        ],
        font_size=13.5, default_color=PROSE_GRAY, line_spacing=1.28, space_after_pt=6,
    )

    # RQ2
    add_textbox(s2, MARGIN_X, 4.56, 0.55, 0.50, text="2.", font_size=21.0, bold=True, color=ACCENT_TEAL)
    add_rich_textbox(
        s2, MARGIN_X + 0.55, 4.58, CONTENT_W - 0.55, 1.40,
        paragraphs=[
            [("RQ2 \u2014 Outreach decisions under fixed budgets", True, TITLE_NAVY)],
            [("When a retention campaign contacts only the top ", False, PROSE_GRAY),
             ("k%", False, PROSE_GRAY, True),
             (" highest-risk customers (5% to 50%), does XGBoost catch meaningfully more churners than logistic regression?", False, PROSE_GRAY)],
        ],
        font_size=13.5, default_color=PROSE_GRAY, line_spacing=1.28, space_after_pt=6,
    )
    set_slide_notes(s2, notes[2])

    # ------------------------------------------------------------------
    # SLIDE 3: DATASET & PROBLEM SETUP
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(s3, "Raw customer records become a clean modelling table", 3)

    # Left column: sample size & split
    add_rich_textbox(
        s3, MARGIN_X, 1.08, 5.55, 0.55,
        paragraphs=[[
            ("7,043", True, TITLE_NAVY),
            ("  customers", False, PROSE_GRAY),
        ]],
        font_size=24.0,
    )
    add_bullet_list(
        s3, MARGIN_X, 1.74, 5.55, 2.35,
        items=[
            [("1,869 churners (26.5%)", True, TITLE_NAVY),
             (" kept at true base rate with no resampling.", False)],
            [("11", True, TITLE_NAVY),
             (" blank total-charges entries (all at tenure 0, 0 churned) set to ", False),
             ("0", True, TITLE_NAVY), ("; ", False), ("0", True, TITLE_NAVY),
             (" other missing cells.", False)],
            [("22", True, TITLE_NAVY), (" exact duplicate feature profiles kept.", False)],
        ],
        font_size=12.5, space_after_pt=8, line_spacing=1.22,
    )
    add_rich_textbox(
        s3, MARGIN_X, 4.10, 5.55, 0.52,
        paragraphs=[[
            ("5,634", True, TITLE_NAVY), (" train ", False, PROSE_GRAY),
            ("/", True, ACCENT_TEAL), (" ", False, PROSE_GRAY),
            ("1,409", True, TITLE_NAVY), (" test", False, PROSE_GRAY),
        ]],
        font_size=20.0,
    )
    add_rich_textbox(
        s3, MARGIN_X, 4.68, 5.55, 1.05,
        paragraphs=[[
            ("80 / 20 stratified split (seed 42); both sets hold 26.5% churn. Note: ", False),
            ("13", True, TITLE_NAVY),
            (" test rows share all 19 predictors with a training row.", False),
        ]],
        font_size=12.2, default_color=PROSE_GRAY, line_spacing=1.24,
    )

    # Right column: 19 predictors
    rx = 6.55
    rw = CONTENT_W - (rx - MARGIN_X)
    add_rich_textbox(
        s3, rx, 1.08, rw, 0.55,
        paragraphs=[[
            ("19", True, TITLE_NAVY),
            ("  predictors ", False, PROSE_GRAY),
            ("(3 numeric, 16 categorical)", False, FOOT_GRAY),
        ]],
        font_size=16.5,
    )
    add_rich_textbox(
        s3, rx, 1.74, rw, 3.10,
        paragraphs=[
            [("Demographics (4): ", True, TITLE_NAVY),
             ("Gender, Senior citizen, Partner, Dependents.", False)],
            [("Services (9): ", True, TITLE_NAVY),
             ("Phone service, Multiple lines, Internet service (DSL / Fiber / No), Online security, Online backup, Device protection, Tech support, Streaming TV, Streaming movies.", False)],
            [("Account & Billing (6): ", True, TITLE_NAVY),
             ("Tenure, Contract term, Paperless billing, Payment method, Monthly charges, Total charges.", False)],
        ],
        font_size=12.3, default_color=PROSE_GRAY, line_spacing=1.24, space_after_pt=9,
    )
    add_bullet_list(
        s3, rx, 4.72, rw, 0.90,
        items=[[
            ("Merged redundant \u201cNo internet/phone service\u201d labels into \u201cNo\u201d so every feature stays clean.", False),
        ]],
        font_size=12.2, space_after_pt=0, line_spacing=1.22,
    )

    # Bottom Source & Licence
    add_hline(s3, MARGIN_X, 5.84, CONTENT_W, color=MUTED_LINE, width_pt=0.75)
    add_rich_textbox(
        s3, MARGIN_X, 5.96, CONTENT_W, 0.72,
        paragraphs=[[
            ("Source & Licence: ", True, ACCENT_TEAL),
            ("IBM Telco Customer Churn (Kaggle BlastChar v1, accessed 7 Dec 2026); \u201cData files \u00a9 Original Authors\u201d, non-commercial coursework.", False, FOOT_GRAY),
        ]],
        font_size=11.5, default_color=FOOT_GRAY, line_spacing=1.20,
    )
    set_slide_notes(s3, notes[3])

    # ------------------------------------------------------------------
    # SLIDE 4: EDA 1 - SEGMENTS
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 4,
        title="Churn concentrates in month-to-month and fiber-optic plans",
        fig_name="s4_eda_segments.png",
        takeaway_segs=[
            ("Month-to-month customers churn at ", False), ("42.7%", True, TITLE_NAVY),
            (" versus ", False), ("2.9%", True, TITLE_NAVY),
            (" on two-year contracts (95% Wilson intervals, training set ", False),
            ("n", False, PROSE_GRAY, True), (" = 5,634). Fiber-optic subscribers churn at ", False),
            ("42.1%", True, TITLE_NAVY),
            (", more than double DSL (18.7%) and nearly six times no internet (7.2%).", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 5: EDA 2 - TENURE & CHARGES
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 5,
        title="Churn peaks in the first months and aligns with higher bills",
        fig_name="s5_eda_tenure_charges.png",
        takeaway_segs=[
            ("Churn peaks at ", False), ("57.5%", True, TITLE_NAVY),
            (" in months 0\u20132, drops to ", False), ("30.8%", True, TITLE_NAVY),
            (" at months 12\u201314, and reaches ", False), ("4.4%", True, TITLE_NAVY),
            (" by months 69\u201372 (median tenure 10 vs. 38 months). Churned customers also pay higher median monthly charges (", False),
            ("79.95", True, TITLE_NAVY), (" vs. ", False), ("64.40", True, TITLE_NAVY), (").", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 6: EDA 3 - INTERACTION HEATMAPS (OPTION A)
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 6,
        title="Combined segments show mostly additive churn shifts",
        fig_name="s6_eda_heatmaps.png",
        takeaway_segs=[
            ("Fiber-optic service raises churn sharply in every contract column (55.1% month-to-month, 18.6% one-year), a consistent shift well suited to logistic regression. Tenure lowers churn mainly inside month-to-month contracts (54.4% to 27.7%).", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 7: FROM PROFILE TO RETENTION CONTACT LIST
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header_and_footer(s7, "From a customer profile to a retention contact list", 7)
    add_textbox(
        s7, MARGIN_X, 1.02, CONTENT_W, 0.34,
        text="Family C: Predictive Machine Learning",
        font_size=13.0, bold=True, color=ACCENT_TEAL,
    )

    # 3 crisp sharp-corner boxes + arrows
    box_w, box_h, box_y = 3.40, 1.25, 1.56
    gap = 0.895
    bx = [MARGIN_X + i * (box_w + gap) for i in range(3)]
    add_rect(s7, bx[0], box_y, box_w, box_h, fill_color=WHITE, line_color=MUTED_LINE, line_pt=1.2)
    add_rich_textbox(
        s7, bx[0] + 0.12, box_y + 0.18, box_w - 0.24, box_h - 0.30,
        paragraphs=[
            [("19 Predictors", True, TITLE_NAVY)],
            [("demographics, services, billing", False, PROSE_GRAY)],
        ],
        font_size=13.0, align=PP_ALIGN.CENTER, line_spacing=1.22, space_after_pt=4,
    )
    add_textbox(
        s7, bx[0] + box_w + 0.08, box_y + 0.34, gap - 0.16, 0.55,
        text="\u2192", font_size=26.0, bold=True, color=ACCENT_TEAL, align=PP_ALIGN.CENTER,
    )

    add_rect(s7, bx[1], box_y, box_w, box_h, fill_color=WHITE, line_color=MUTED_LINE, line_pt=1.2)
    add_rich_textbox(
        s7, bx[1] + 0.12, box_y + 0.18, box_w - 0.24, box_h - 0.30,
        paragraphs=[
            [("Risk Score (0 to 1)", True, TITLE_NAVY)],
            [("predicted churn probability", False, PROSE_GRAY)],
        ],
        font_size=13.0, align=PP_ALIGN.CENTER, line_spacing=1.22, space_after_pt=4,
    )
    add_textbox(
        s7, bx[1] + box_w + 0.08, box_y + 0.34, gap - 0.16, 0.55,
        text="\u2192", font_size=26.0, bold=True, color=ACCENT_TEAL, align=PP_ALIGN.CENTER,
    )

    add_rect(s7, bx[2], box_y, box_w, box_h, fill_color=WHITE, line_color=ACCENT_TEAL, line_pt=1.6)
    add_rich_textbox(
        s7, bx[2] + 0.12, box_y + 0.18, box_w - 0.24, box_h - 0.30,
        paragraphs=[
            [("Rank & Contact Top ", True, TITLE_NAVY), ("k%", True, TITLE_NAVY, True)],
            [("match retention capacity", False, PROSE_GRAY)],
        ],
        font_size=13.0, align=PP_ALIGN.CENTER, line_spacing=1.22, space_after_pt=4,
    )

    # Two borderless comparison columns
    add_rich_textbox(
        s7, MARGIN_X, 3.26, 5.65, 1.90,
        paragraphs=[
            [("Fixed 0.50 score cutoff (unfair)", True, TITLE_NAVY)],
            [("Flags ", False), ("22.5%", True, TITLE_NAVY),
             (" of test customers under LR versus ", False), ("21.1%", True, TITLE_NAVY),
             (" under XGBoost, confounding ranking quality with list size.", False)],
        ],
        font_size=13.5, default_color=PROSE_GRAY, line_spacing=1.28, space_after_pt=8,
    )
    add_rich_textbox(
        s7, 6.85, 3.26, 5.81, 1.90,
        paragraphs=[
            [("Budget-matched top-", True, ACCENT_TEAL),
             ("k%", True, ACCENT_TEAL, True),
             (" list (fair)", True, ACCENT_TEAL)],
            [("Sorts scores from highest to lowest and contacts the exact same share of customers (e.g., top 10%, 20%, 30%) for both models.", False)],
        ],
        font_size=13.5, default_color=PROSE_GRAY, line_spacing=1.28, space_after_pt=8,
    )

    add_takeaway(
        s7,
        [("Ranking customers by predicted churn risk separates true targeting quality from arbitrary cutoffs and mirrors how retention campaigns operate under fixed staffing budgets.", False)],
        y=5.76, h=0.95, font_size=12.5,
    )
    set_slide_notes(s7, notes[7])

    # ------------------------------------------------------------------
    # SLIDE 8: TWO SCORING ENGINES
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 8,
        title="Two scoring engines: smooth linear sum vs. step-shaped trees",
        fig_name="s8_models_mechanism.png",
        subtitle="Family C: Predictive Machine Learning",
        takeaway_segs=[
            ("Logistic regression (1 setting, ", False), ("C", False, PROSE_GRAY, True),
            (" = 70.17) passes one weighted sum through a smooth S-curve. XGBoost (6 settings) chose 379 depth-1 trees (learning rate 0.05) that bend single predictors into steps without feature interactions.", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 9: FAIR VALIDATION & METRICS
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header_and_footer(s9, "How we evaluate and compare both models fairly", 9)

    # Left column (a)
    add_textbox(
        s9, MARGIN_X, 1.10, 5.65, 0.36,
        text="(a) Leakage-free validation", font_size=14.5, bold=True, color=TITLE_NAVY,
    )
    # 80 / 20 stacked bar
    bar_y, bar_h = 1.60, 0.48
    add_rect(s9, MARGIN_X, bar_y, 4.35, bar_h, fill_color=TITLE_NAVY, line_color=None)
    add_textbox(
        s9, MARGIN_X, bar_y, 4.35, bar_h,
        text="Train: 5,634 (80%)", font_size=11.5, bold=True, color=WHITE,
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rect(s9, MARGIN_X + 4.43, bar_y, 1.15, bar_h, fill_color=ACCENT_TEAL, line_color=None)
    add_textbox(
        s9, MARGIN_X + 4.43, bar_y, 1.15, bar_h,
        text="Test: 20%", font_size=11.0, bold=True, color=WHITE,
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_bullet_list(
        s9, MARGIN_X, 2.30, 5.65, 3.10,
        items=[
            [("10-fold CV", True, TITLE_NAVY),
             (" on training rows for model comparison; ", False),
             ("5-fold inner CV", True, TITLE_NAVY), (" for setting selection.", False)],
            [("Numeric scaling fits strictly inside CV for LR only; ", False),
             ("1,409", True, TITLE_NAVY), (" test rows stay locked until the end.", False)],
            [("Checked against default LR (", False), ("C", False, PROSE_GRAY, True),
             (" = 1) and default XGBoost baselines.", False)],
        ],
        font_size=12.6, space_after_pt=11, line_spacing=1.25,
    )

    # Right column (b)
    add_textbox(
        s9, 6.72, 1.10, 5.94, 0.36,
        text="(b) Metrics built for 26.5% churn", font_size=14.5, bold=True, color=TITLE_NAVY,
    )
    add_bullet_list(
        s9, 6.72, 1.58, 5.94, 3.85,
        items=[
            [("Why not plain accuracy?", True, TITLE_NAVY),
             (" Predicting nobody churns already scores ", False),
             ("73.5%", True, TITLE_NAVY), (" accuracy while missing every churner.", False)],
            [("PR-AUC:", True, TITLE_NAVY),
             (" Precision-recall ranking quality above a 0.265 random baseline.", False)],
            [("Cumulative gains:", True, TITLE_NAVY),
             (" Share of all churners captured as outreach grows from 0% to 100%.", False)],
            [("Recall at top-", True, TITLE_NAVY), ("k%", True, TITLE_NAVY, True), (":", True, TITLE_NAVY),
             (" Share of churners caught inside a fixed contact budget.", False)],
        ],
        font_size=12.6, space_after_pt=10, line_spacing=1.25,
    )

    add_takeaway(
        s9,
        [("Pipeline-isolated cross-validation prevents data leakage, while PR-AUC, cumulative gains, and budget-matched recall measure performance directly relevant to retention teams.", False)],
        y=5.76, h=0.95, font_size=12.5,
    )
    set_slide_notes(s9, notes[9])

    # ------------------------------------------------------------------
    # SLIDE 10: RQ1 RESULTS
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 10,
        title="RQ1: XGBoost leads by +0.0068 PR-AUC in cross-validation",
        fig_name="s10_rq1_results.png",
        takeaway_segs=[
            ("Cumulative gains overlap (51.2% LR vs. 50.8% XGB at 20% budget), and the CV PR-AUC gap (", False),
            ("+0.0068 \u00b1 0.0118", True, TITLE_NAVY),
            (", 8/10 folds) is smaller than fold variation. Caveat: the +0.0399 test PR-AUC gap reflects split noise across 374 churners.", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 11: RQ2 RESULTS
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 11,
        title="RQ2: Recall differences flip sign 8 times across outreach budgets",
        fig_name="s11_rq2_budget_sweep.png",
        takeaway_segs=[
            ("Across 46 outreach budgets (5%\u201350%), mean recall difference stays within ", False),
            ("\u22120.0040 to +0.0120", True, TITLE_NAVY),
            (" (34 positive, 11 negative, 1 tie at 33%, 8 sign changes). With 45 of 46 bands including zero (only ", False),
            ("k", False, PROSE_GRAY, True), (" = 25% clears zero), differences sit within noise.", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 12: CONFUSION MATRICES
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 12,
        title="Top 20% test budget catches 186 vs. 187 churners",
        fig_name="s12_confusion_top20.png",
        takeaway_segs=[
            ("Out of 1,409 held-out test customers (374 churners), logistic regression catches ", False),
            ("186", True, TITLE_NAVY), (" churners and XGBoost catches ", False),
            ("187", True, TITLE_NAVY),
            ("\u2014a 1-customer difference. Before setting selection, default XGBoost (0.633 CV PR-AUC) trailed default LR (0.664).", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 13: DRIVERS & TENURE FIT
    # ------------------------------------------------------------------
    add_figure_slide(
        prs, notes, 13,
        title="Both models rely on the same drivers and track tenure closely",
        fig_name="s13_drivers_tenure.png",
        takeaway_segs=[
            ("Tenure and Internet service top both models; LR shows larger drops because correlated billing features share linear weight. Across test tenure bins, XGBoost tracks months 0\u201312 slightly closer (50.8% vs. 47.8% against 55.6% observed).", False),
        ],
    )

    # ------------------------------------------------------------------
    # SLIDE 14: FINDINGS, RECOMMENDATION & LIMITS
    # ------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header_and_footer(s14, "Findings, business recommendation, and four study limits", 14)

    add_bullet_list(
        s14, MARGIN_X, 1.30, CONTENT_W, 3.60,
        items=[
            [("RQ1. ", True, TITLE_NAVY),
             ("In 10-fold CV, XGBoost leads logistic regression by only ", False),
             ("+0.0068", True, TITLE_NAVY),
             (" PR-AUC (\u00b10.0118 fold SD) and captures virtually identical cumulative gains (51.2% LR vs. 50.8% XGB at 20% budget), because its depth-1 trees act additively like LR.", False)],
            [("RQ2. ", True, TITLE_NAVY),
             ("Across 46 outreach budgets (5%\u201350%), recall differences flip sign ", False),
             ("8 times", True, TITLE_NAVY),
             (" and 45 of 46 error bands include zero; at a 20% held-out test budget, both models differ by ", False),
             ("1 churner", True, TITLE_NAVY), (" (186 vs. 187 out of 374).", False)],
            [("Recommendation. ", True, TITLE_NAVY),
             ("Deploy ", False), ("logistic regression", True, TITLE_NAVY),
             (" for transparency and low maintenance; pick top-", False),
             ("k%", False, PROSE_GRAY, True),
             (" by call-centre capacity (LR test set: top 10% \u2192 28% recall / 74% prec; 20% \u2192 50% / 66%; 30% \u2192 65% / 57%).", False)],
        ],
        font_size=13.2, space_after_pt=12, line_spacing=1.26,
    )
    add_hline(s14, MARGIN_X, 5.10, CONTENT_W, color=MUTED_LINE, width_pt=0.75)
    add_rich_textbox(
        s14, MARGIN_X, 5.26, CONTENT_W, 1.40,
        paragraphs=[[
            ("Study limits: ", True, TITLE_NAVY),
            ("(1) Single 7,043-customer snapshot without formal hypothesis tests; (2) no contact-cost or customer-value model; (3) 26.5% class balance and 22 duplicate profiles kept (13 test rows match a training row); (4) asymmetric search (40 configs of 6 XGB settings vs. 27 values of 1 LR setting) without nested CV.", False, PROSE_GRAY),
        ]],
        font_size=12.0, default_color=PROSE_GRAY, line_spacing=1.26,
    )
    set_slide_notes(s14, notes[14])

    # ------------------------------------------------------------------
    # SLIDE 15: REFERENCES
    # ------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_header_and_footer(s15, "References", 15)

    add_bullet_list(
        s15, MARGIN_X, 1.18, CONTENT_W, 4.90,
        items=[
            [("BlastChar, \u201cTelco customer churn,\u201d Kaggle dataset (IBM sample data), version 1, 2018. Available: kaggle.com/datasets/blastchar/telco-customer-churn (accessed Dec. 7, 2026).", False)],
            [("T. Chen and C. Guestrin, \u201cXGBoost: A scalable tree boosting system,\u201d in ", False),
             ("Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining", False, PROSE_GRAY, True),
             (", 2016, pp. 785\u2013794.", False)],
            [("T. Saito and M. Rehmsmeier, \u201cThe precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,\u201d ", False),
             ("PLOS ONE", False, PROSE_GRAY, True),
             (", vol. 10, no. 3, e0118432, 2015.", False)],
            [("R. van den Goorbergh, M. van Smeden, D. Timmerman, and B. Van Calster, \u201cThe harm of class imbalance corrections for risk prediction models,\u201d ", False),
             ("J. Amer. Med. Inform. Assoc.", False, PROSE_GRAY, True),
             (", vol. 29, no. 9, pp. 1525\u20131534, 2022.", False)],
            [("E. Christodoulou ", False), ("et al.", False, PROSE_GRAY, True),
             (", \u201cA systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models,\u201d ", False),
             ("J. Clin. Epidemiol.", False, PROSE_GRAY, True),
             (", vol. 110, pp. 12\u201322, 2019.", False)],
        ],
        font_size=12.4, space_after_pt=10, line_spacing=1.24,
    )
    add_textbox(
        s15, MARGIN_X, 6.20, CONTENT_W, 0.40,
        text="Full bibliography in the accompanying paper.",
        font_size=12.2, italic=True, color=FOOT_GRAY,
    )
    set_slide_notes(s15, notes[15])

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
