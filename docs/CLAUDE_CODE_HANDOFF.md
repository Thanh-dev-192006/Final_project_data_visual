# Claude Code handoff: Final Individual Project (Telco churn, LR vs XGBoost)

Reply to the user in Vietnamese. All code, comments, README and paper text in English.
Submission is due TODAY (7 Dec 2026). Work in the tier order of Section 8.

Contents
1. Repo, environment and tools
2. The assignment brief (lecturer's PDF, summarised)
3. Lecturer's latest feedback to the class (7 Dec)
4. Week 9 lecture: academic writing and figure rules (summarised)
5. Project facts and key results
6. Standing rules for this project
7. Current state and open issues
8. Implementation plan
9. Final checklist before submission

---

## 1. Repo, environment and tools

- Local repo (re-cloned after the original folder was deleted): `D:\Data_visual_final_term\Final_project_data_visual`
- Read `CLAUDE.md` and `HANDOFF.md` first. HANDOFF has known inaccuracies: it says no tuned value hit a search-range edge (false: depth = 1 is the lower bound, 379 trees is near the upper bound of 400); `config.py` says "Plain grid, 20 values" (actual: 27). The paper's Methods already states the truth.
- Python 3.12, `cnsplots==0.8.0`, scikit-learn 1.9.1, xgboost 3.4.1 (`requirements.txt`). cnsplots fails to install on Python 3.13.
- Pipeline scripts: `scripts/01_prepare_data.py` … `05b_permutation_importance.py`; figures: `python scripts/06_make_figures.py` (reads saved predictions and tables only, fits no model).
- Paper sources: `paper/main.tex, abstract.tex, introduction.tex, methods.tex, results.tex, discussion.tex, appendix.tex, references.tex`. `IEEEtran.cls` is not in the repo: compile on Overleaf or add the class file. `main.tex` uses `\graphicspath{{figures/}{../figures/}}`.
- Checker: `python paper/check_paper.py [--no-build]` from the repo root. It builds with latexmk and checks undefined refs/cites, overfull boxes, TODO markers, banned words in Results, overclaim words, code identifiers in prose, that every decimal number traces to `results/tables`, `results/logs/tuning.json`, `config.py` or `data/processed`, and the word count. This is an older version (a newer one was lost). Last run: 0 ERROR, 3 WARN (author TODOs), 0 REVIEW; prose 2,436 words, prose + captions 2,726.
- Commit and push early and after every milestone. `paper/` and figure edits were never in git before and were lost once.

---

## 2. The assignment brief (lecturer's PDF, summarised)

Course: Research Through Data Visualisation (FDA, NEU). Lecturer: Thai Hoa Ngo, MSc.

**Challenge: Explore, Understand, Explain.** Find a meaningful problem, use a technique and evidence to answer your own questions, and make the method and findings understandable to a new audience. The most complex technique is not needed: a question, a defensible process and a clear explanation are. Use words and visualisations to explain the reasoning and the evidence.

**Visualisation is assessed on three objectives**
1. Visual Design: appropriate, accurate, readable visualisations.
2. Visual Evidence: explore data and reveal meaningful patterns, comparisons or relationships.
3. Visual Storytelling: connect visual evidence to the research questions and communicate findings clearly.

**Visualisation supports the whole research process**
| Stage | Purpose | Typical visuals |
|---|---|---|
| Explore | Understand data; discover patterns and anomalies | Distributions, scatter plots |
| Explain | Illustrate how the selected technique works | Conceptual diagrams, worked examples |
| Validate | Check assumptions and analytical results | Diagnostic plots, residual plots |
| Communicate | Present findings and support conclusions | Comparison charts, annotated figures |

**Explaining the technique**: help someone unfamiliar understand (1) what problem it solves, (2) why it fits the RQs, (3) what data it needs, (4) how it works in principle, (5) what its outputs mean. "Show your understanding and how you made it, not just AI-generated content."

**Each visual should do a job**: show relevant distributions or differences; reveal a finding linked to an RQ; make comparisons easy and accurate; help the audience interpret the evidence.

**Three deliverables**
1. Research paper: IEEE conference style, max 3,000 words main text (references and appendices excluded); figures and tables integrated into the argument; sources cited consistently. Suggested structure: Abstract and keywords; Introduction, Literature Review and RQs; Methodology (data and technique); Results and visual evidence; Discussion and conclusion; References. Quality standard: methods grounded in credible sources; procedures and key checks clear enough to review.
2. Defence slides (PDF/LaTeX or PPTX): visual-first. Present as if the examiner has never met the technique. Flow: Problem and RQs → Technique explained visually → Key findings and figures → Conclusion and limits. In the talk and Q&A explain what you did, why, and what the evidence does and does not show.
3. Reproducible work: data files or source links; code/notebooks; README with steps to reproduce; dependencies and key references. A reviewer must be able to answer: which data, which steps generated the figures, which assumptions and checks matter.

**Rubric (100 points, final score = total / 10)**
| Item | Max |
|---|---|
| RQs clear, meaningful, feasible, answerable with data | 10 |
| Appropriate data and method; sound procedures, checks, justified conclusions | 15 |
| Correct understanding of the technique's purpose, logic, process and outputs | 15 |
| Clear explanation with words, diagrams and examples for a new audience | 10 |
| Visual Design: appropriate, accurate, readable charts | 10 |
| Visual Evidence: meaningful patterns, comparisons, relationships | 10 |
| Visual Storytelling: visuals connected to RQs, findings communicated clearly | 10 |
| Academic Writing: structured paper, references, figures and tables | 5 |
| Oral Presentation: clear, logical, engaging | 10 |
| Oral Defence: accurate evidence-based answers, understanding of limitations | 5 |

**Before you submit**: Can I explain my RQ and method? Do my visuals provide evidence for my findings? Are my procedures grounded and verifiable? Is the paper clearly written, structured and referenced? Can I defend what I did and concluded?

---

## 3. Lecturer's latest feedback to the class (7 Dec)

General feedback after other students' demo talks (not about this project specifically):
- Submit one zip named `MSV_HoTen_Lop` containing at least: slides, paper, project repo.
- Students still present an ML/AI project instead of what the course asks for (research through visualisation).
- The visualisation must cover: (1) data profiling & preparation, (2) EDA, (3) technique diagram/architecture, (4) results, findings and model validation ("kiểm định mô hình").
- The talk is 10 minutes: select only the most essential visuals and paper content. Talking fast or showing off complex techniques the examiner cannot follow still scores badly.

How to apply it here: this feedback governs the SLIDES (visual-first, little ML jargon). The PAPER keeps full academic style (Section 4). Both should cover the four items above.

---

## 4. Week 9 lecture: academic writing and figure rules (summarised)

Source: "Academic Visualisation & Research Communication", Data Visualisation week 9 (Trong-Nghia Nguyen, PhD). Its running example (WDBC: LR vs ensembles, 5-fold CV) has the same shape as this project.

**4.1 Research and contribution**
- Scientific research: systematic, verifiable, new, public. Contribution = novelty + significance + soundness. This project's contribution type is a new empirical finding.
- Peer-review criteria: originality (Intro, Related Work), quality (Methods, Results), clarity (whole paper, figures), significance (Discussion). Reviewers look at figures and tables first.
- Scientific paper vs course report: an argument (claim → evidence), not a chronological narrative; known methods are cited, not re-explained from scratch; results are selected to support claims; tone is precise and objective, with certainty matched to evidence.

**4.2 Language conventions**
- Hedging scale (strong → weak): demonstrates → shows → indicates → suggests → may. One dataset, no external validation → "suggest/may".
- Tense: present for established knowledge, past for what we did and found.
- Numbers always with units and uncertainty (SD, 95% CI). One term per concept.
- Cite-worthiness: common knowledge needs no citation; own findings refer to own Fig./Table; attributed claims (others' ideas, results, data, software) require a citation. When unsure, cite. Datasets and software (scikit-learn, cnsplots) are cited too.
- Integrity: no fabrication, falsification or plagiarism; avoid p-hacking, HARKing and cherry-picking; representative samples are chosen by a stated rule. Generative AI cannot be an author; its use must be disclosed and the author stays responsible.

**4.3 Writing order (IMRaD)**: write Methods → Results → Discussion → Introduction + Related Work → Conclusion → Abstract + Title.
- Methods: enough detail to repeat the study: data → preprocessing → method → baselines → setup (split, metrics, tests). Transparency pillars: data source, licence, inclusion/exclusion and n at each step; hyperparameters, split, statistical tests; code, seed, library versions; limitations (sample size, bias, generalisability). Golden rule: show the data. (The lecture lists Methods visuals as framework/model figure, workflow diagram and dataset table; the user decides on workflow/architecture figures, do not propose them.)
- Results: claim → evidence → reference (Fig./Table). No interpretation: no "because", no "suggests".
- Discussion: build a strength–weakness matrix for the method and the baselines (criterion × model × evidence). Paragraph pattern: finding → why → prior work → limitation → implication.
- Gap and contributions come from the matrix: our clear strengths → contributions; baseline weaknesses → gap; our weaknesses → limitations / future work.
- Introduction: Context → What is known → Gap → Contribution. Related Work organised by theme, not paper by paper; end each theme paragraph with "However, …" leading to the gap.
- Conclusion: 3–5 sentences: question → finding → meaning → next step; no new results, no claims beyond the evidence.
- Abstract in 5 sentences: Context, Gap/Aim, Method, Result, Implication. A good title states the finding.
- Consistency check: a Contribution–Method–Evidence table; an empty cell means drop the claim or run the experiment. Each evidence cell is a figure panel to draw (the figure storyboard).

**4.4 Figures, tables, diagrams**
- Form: figure when readers look at patterns; table when they look up exact values; diagram when they follow a process. A figure and a table of the same result should complement, not duplicate.
- Tables: three-line (booktabs) format, units in the header, state the statistic (mean ± SD, median [IQR], n (%)), consistent decimals; table title above, figure caption below.
- Multi-panel results figures (Nature style) follow the order of the argument: representative samples → overall quantity → comparison → errors and explanation. Write the claim first, then choose only the panels that support it. Plan the layout at final width (183 mm) with `cns.placeholderplot()`.
- Representative samples / error analysis: chosen by a stated rule (e.g. percentiles of p), always include false positives and false negatives, label each case (ID, truth, predicted p). Error panels show where and why the model fails: material for the Discussion.
- Caption: (1) claim / finding, (2) panels, (3) statistics (test and correction), (4) n and unit; error-bar definition and abbreviations. Template: "Fig. N | <finding>. a, … b, … <error bars>. <n and unit>. <test + correction>."
- Journal figure specifications: width 89 mm (1 column) or 183 mm (2 columns); max height 170 mm; Arial/Helvetica 5–7 pt; vector PDF; no red–green, no rainbow; panel labels Nature-style a, b, c (Cell/Science: A, B, C). Draw at final print size.
- Seven principles: labels = variable + unit (never code names like `mean_radius`); captions stand alone with the finding first; legends never cover data, prefer direct labels; annotate only what matters (P, n, reference lines); bars start at 0, shared axes for compared panels; show and name uncertainty (SD, SEM, 95% CI), plot every point when n is small; colour-blind-safe palette, one object = one colour across the paper.
- Okabe–Ito palette: #000000, #E69F00, #56B4E9, #009E73, #F0E442, #0072B2, #D55E00, #CC79A7.

**4.5 cnsplots**
- Built on matplotlib, seaborn-like API; multi-panel layouts in mm; panel labels a, b, c; PDF with embedded fonts.
- Catalogue: distributions (boxplot, violinplot, stripplot, barplot, histplot, kdeplot, ridgeplot); relationships (scatterplot, regplot, lineplot, slopeplot, heatmapplot); model evaluation (rocplot, precisionrecallplot, calibrationplot, confusionplot, forestplot); flows (sankeyplot, vennplot, upsetplot, pieplot, donutplot); layout (figure, multipanel, placeholderplot, savefig). "Pick the function from the claim, not from the catalogue."
- Statistical annotation via `pairs=`: boxplot/violinplot Mann–Whitney U; barplot Welch's t; paired data (`subject=`) paired t or Wilcoxon; `rocplot(pairs=)` DeLong; several pairs need `p_adjust=`. Always name the test and correction in the caption.
- `mp.panel()` sizes are axes only (labels added outside; too wide → panels wrap). Not every piece of information belongs inside the figure (e.g. P-values covering a legend → move to caption).
- Cite: Rashidi, F. (2026). cnsplots.

---

## 5. Project facts and key results

- RQ1: How much does XGBoost improve over logistic regression in predicting churn? RQ2: Does that advantage hold when the decision threshold or operating point (contact budget) changes? Only these two RQs.
- Data: IBM Telco Customer Churn, 7,043 customers, 21 columns, 19 predictors after dropping the ID, churn 26.54%. 11 blank TotalCharges (all tenure 0, none churned) set to 0. "No internet service"/"No phone service" merged to "No". 22 exact duplicate rows kept. Stratified 80/20 split, seed 42: train 5,634 (1,495 churners), test 1,409 (374).
- Models: LR with L2 penalty, one-hot + standardisation inside scikit-learn pipelines; XGBoost, learning rate fixed 0.05. Tuned on 5-fold log-loss: LR 27 log-spaced C (selected C = 70.2); XGB random search of 40 configs (selected 379 trees of depth 1). Baselines: LR C = 1, XGB library defaults. No resampling or class weights.
- Evaluation: 10-fold OOF predictions on train = main evidence (mean ± SD over folds); test = check. Metrics: PR-AUC (primary), ROC-AUC, log-loss, Brier, calibration. Δ positive = XGB better (XGB − LR for PR-AUC/ROC-AUC; LR − XGB for log-loss/Brier). Operating points: top-k% budgets (10/20/30%, sweep 5–50% step 1%), 0.5 threshold as reference. Permutation importance on test. No formal significance test was run.
- Key results: tuned XGB vs LR OOF ΔPR-AUC +0.0068 (SD 0.0118, 8/10 folds), ΔROC-AUC +0.0036, Δlog-loss +0.0048, ΔBrier +0.0013 (6/10). Test ΔPR-AUC +0.0399. Default XGB worse than default LR on all metrics. At 0.5, XGB higher precision, lower recall, flags fewer (21.1% vs 22.5%). Matched budgets: mean Δrecall positive at 34/46, changes sign 10 times, ±1 SD band includes zero at 45/46 (exception k = 25%) → "conditional", read as within noise.

---

## 6. Standing rules for this project

1. Every number comes from real code output (`results/tables/*.csv`, `results/logs/tuning.json`, `config.py`, `data/processed`). Any newly computed statistic must be written to a CSV in `results/tables/` by a script in the repo. Never estimate, recall or invent numbers. If a number in the paper disagrees with the code output, stop and report it.
2. Follow the brief (Section 2). Only RQ1 and RQ2.
3. Check every paragraph against week 9 (Section 4): claim → evidence; Results without interpretation; hedging matched to evidence (never demonstrate/prove/outperform/significant); untested explanations labelled; no causal language from correlations; every attributed claim verified against the source before it is written; no code identifiers in prose (no CamelCase column names or library parameter names; those only in the appendix hyperparameter table); one term per concept.
4. Captions: finding first, short, no stacked parenthetical asides.
5. Figures: readable labels (no raw column names, no "OOF"/"AP"), consistent colours (LR #E69F00 orange, XGB #0072B2 dark blue and dashed where both are lines; churned #CC79A7, stayed #999999), readable in greyscale, legends never over data. cnsplots for frame and style; matplotlib allowed for extra elements.
6. Delivery protocol: after every edit run `check_paper.py`, fix all ERROR/WARN (except author TODOs), read the compiled PDF against Section 9, and when a defect is found fix the whole class of defect across the paper. Do not ask permission to fix defects already pointed out. In the final reply state what was checked and what could not be checked.
7. Slides: visual-first, one message per slide, minimal ML jargon, organised by the four items in Section 3. Paper: full academic style.
8. Do not suggest a workflow or architecture diagram unless the user asks. A draft `fig_workflow` exists outside the repo; do not add it.

---

## 7. Current state and open issues

**Done**
- Fig. 2 (concept diagram) removed from the paper together with every sentence that depended on it (including untraceable log-odds numbers 3.80/2.61/1.20/0.63). Current paper numbering: Fig. 1 = `fig1.pdf` (EDA), Fig. 2 = `fig3.pdf` (threshold-free), Fig. 3 = `fig4.pdf` (operating points), Fig. 4 = `fig5.pdf` (importance + tenure fit).
- `06_make_figures.py` updated: short axis labels; readable feature names (`FEATURE_NAMES`); legends "PR-AUC …", "No skill …", full model names; XGB recoloured dark blue and dashed (`restyle_xgb`); smaller confusion matrices; legends moved off data. Captions shortened. Dataset column names in prose replaced by plain words. Orphaned "Appendix" heading removed (Table IV caption says "(appendix)").
- One independent subagent audit was run; its high/medium items were fixed.

**Open issues (fix, or ask the user where marked)**
- Author name, email, dataset URL / access date / licence: TODO, ask the user.
- Verify Breiman 2001 for "permutation importance is hard to read with correlated predictors".
- Limitations (2) "probably more for XGB": unsupported; remove or label as speculation.
- Abstract reports test gain +0.0399 without the small-test-set caveat.
- Table III "Strengths and weaknesses" is the week-9 strength–weakness matrix, so keep the idea, but make every cell a measured result with evidence (current wording is partly colloquial; "Recall at budgets" cell wraps awkwardly).
- Table II: Lift column alignment; Δ recall placement.
- Related Work: the three theme paragraphs end with "However, …". This matches week 9 (do not remove), but vary the wording so it does not read as a template.
- Fig. 1 is EDA but sits in Methodology and floats to the top of page 2. Ask the user: move Fig. 1 and the EDA paragraph to a short "Data Exploration" subsection at the start of Results?
- Panel labels are bold "a, b" (Nature style). Week 9 endorses Nature-style a, b, c; IEEE journal guides use "(a)" centred below. Keep unless the user asks otherwise.
- Technique explanation is now text-only in the paper: check Methods answers the brief's five questions; define recall and precision in one sentence; expand "why it fits the RQs" by 1–2 sentences.
- No statistical test was run (week 9 expects named tests where comparisons are claimed). See R8.

---

## 8. Implementation plan

The user allows replacing or adding plots freely; existing plots need not be kept.

### 8.1 Data profiling & preparation
| # | Visual | Message | Source | Where |
|---|---|---|---|---|
| P1 | Dataset profile (booktabs table): types (3 numeric, 16 categorical), missing values per column, 22 duplicates, churn rate train/test | Clean data, one small defect, 26.5% class imbalance | `data/raw`, `data/processed` | Paper table; slide visual |
| P2 | Scatter TotalCharges vs tenure, highlighting the 11 blank rows (all tenure 0) | Setting them to 0 is justified (no charges yet) | `data/raw` | Slide; paper if words allow |
| P3 | Before/after merging "No internet service" for the 6 service columns | Merge loses no information | `data/raw` | Slide only |

### 8.2 EDA linked to the RQs
| # | Visual | Message linked to RQ | Replace / add |
|---|---|---|---|
| E1 | Churn rate vs tenure (monthly bins, 95% CI band) | Strong non-linear fall in year 1, then flat → motivates comparing a linear model with trees | Replace Fig. 1d histogram |
| E2 | Monthly charges by churn (KDE or violin) | Non-monotone relation → more evidence of non-linearity | Replace payment-method panel (redundant with contract) |
| E3 | Churn-rate heatmap, contract × internet service | Checks for interactions; a near-additive pattern is consistent with depth-1 XGB (no interactions) matching LR | Add |
| E4 | Predictor correlation heatmap (Pearson for numeric, Cramér's V for categorical) | Supports the Discussion on correlated predictors and permutation importance (now only r = 0.83 in text) | Add |
| E5 | Class imbalance | Reason for PR-AUC and top-k comparison | Fold into P1 |

New Fig. 1 (4 panels): a contract, b internet service, c E1, d E2. E3/E4 as a second EDA figure, or slides only if words run out.

### 8.3 Results, findings & model validation
| # | Visual | Message | Replace / add |
|---|---|---|---|
| R1 | Cumulative gains curve (% churners captured vs % customers contacted), both models | Most readable form of RQ2: the curves almost coincide at every budget | Replace ROC panel (curves overlap, low information) |
| R2 | Per-fold PR-AUC slopegraph LR → XGB (`cns.slopeplot`) | 8/10 folds better, but small relative to fold spread | Replace or complement the per-fold Δ panel |
| R3 | CV mean ± SD vs test value per metric (`cns.dumbbellplot`) | Validation: the test gain lies outside the CV spread → test is one draw, not the headline | Add |
| R4 | Default → tuned per model (dumbbell) | XGB needed tuning to match LR; LR barely changed | Add |
| R5 | Budget sweep (Δrecall ± 1 SD) and confusion matrices | Main RQ2 evidence | Keep |
| R6 | Threshold panel (6 lines) | Too busy to read quickly | Simplify (recall only) or move to slides/appendix |
| R7 | Permutation importance; observed vs predicted by tenure | Model explanation | Keep |
| R8 | Named statistical test on the test set, e.g. DeLong for ROC-AUC (`cns.rocplot(pairs=...)`) or a paired test over folds; report test and P in the caption | Week 9 expects named tests for comparisons; supports "no clear difference" | Add if time; state the method in Methods |
| R9 | Error analysis: most confident false positives and false negatives (chosen by rule) for both models, small table or profile panel | Where and why the models fail (week 9) | Tier 2 |

### 8.4 Order of work
- **Tier 1 (must do today):** new Fig. 1 (E1, E2) + P1 table; R1 replacing ROC; R3 validation figure; save every new statistic to CSV; update Methods/Results/captions; run `check_paper.py`; compile.
- **Tier 2 (if time):** R8; E3, E4 (slides at least); R2, R4; simplify R6; R9; P2, P3 for slides.
- **Then:** independent subagent audit of figures (print-size readability, greyscale, overlaps, caption–figure match, naming) and layout (float placement, reference order); fix confirmed issues; commit; slides; submission zip.

### 8.5 Constraints
- Word budget: about 270 words left if captions count; Tier 1 costs about 120–180. Put extras on slides if words run out.
- New EDA figures in a new script `scripts/08_eda_figures.py`; result figures in `06_make_figures.py`; same cnsplots style and `config.py` constants; outputs `figures/*.pdf` (paper) and `*.png` (slides).
- Update README with the new scripts so the reproducibility trail stays complete.

---

## 9. Final checklist before submission

Paper
- [ ] `check_paper.py`: 0 ERROR; all WARN resolved (author name, email, dataset source filled).
- [ ] Contribution–Method–Evidence table has no empty cell (C1 → Table I + threshold-free figure; C2 → Table II + budget figure).
- [ ] Results: claim → evidence → reference only; Discussion: finding → why → prior work → limitation → implication.
- [ ] Hedging matches evidence; untested explanations labelled; every citation verified.
- [ ] Captions: finding first; panels, n, error-bar definition, tests named.
- [ ] Figures: 89 or 183 mm, 5–7 pt, vector, Okabe–Ito, readable in greyscale, no code names, legends off data.
- [ ] Limitations cover every threat Methods admits (imbalance, tuning budget, single split, no formal test unless R8 is done, duplicates).
- [ ] Abstract in five moves; every abstract number also in Results; Conclusion 3–5 sentences, no new results.
- [ ] Main text ≤ 3,000 words.

Slides (10 minutes)
- [ ] Problem and RQs → data profiling & preparation → EDA → technique explained visually → results & validation → conclusion and limits.
- [ ] One message per slide, title = finding; minimal jargon.

Reproducibility and submission
- [ ] README: steps to reproduce every figure and table; dependencies; data source.
- [ ] Everything committed and pushed.
- [ ] One zip `MSV_HoTen_Lop` with slides, paper (PDF + sources) and repo.
