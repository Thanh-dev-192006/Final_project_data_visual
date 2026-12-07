# Claude Code handoff: Final Individual Project (Telco churn, LR vs XGBoost)

> **Historical snapshot, superseded.** This was the work plan at commit `edda23a` (7 Dec 2026, 02:30). Several items below were done or changed afterwards (e.g. 8 sign changes, not 10; Fig. 2a is a gains curve, not ROC; Fig. 1 is in Results). For the current state use `HANDOFF.md`, `docs/key_numbers.md` and `paper/`.

Reply to the user in Vietnamese. Code, comments, README, paper and slide text in English.
**Submission is due 7 Dec 2026 (today).** State verified on 7 Dec 2026, 02:30, at commit `edda23a`.

Contents
0. Start here (first 15 minutes)
1. Repo, environment, tools
2. Rules that apply to every edit
3. Verified current state
4. Open issues
5. Plan for today (time-boxed, with cut rules)
6. Verification protocol
7. Final checklist
- Appendix A. Assignment brief and rubric
- Appendix B. Lecturer feedback (7 Dec)
- Appendix C. Week 9 writing and figure rules (reference)

---

## 0. Start here (first 15 minutes)

1. Read `CLAUDE.md`, then this file. `HANDOFF.md` has the full method history but contains stale claims (Section 3.3). If it disagrees with this file or the code, trust the code.
2. Run `git status`. Commit anything uncommitted before you edit (`paper/` was lost once because it was never committed).
3. Set up the environment (Section 1). Without `.venv`, `pytest` and the pipeline cannot run.
4. Ask the user **all blocking questions in one message** (Section 4.1). Do not wait for the answers: start on Tier 1 work that does not depend on them.

---

## 1. Repo, environment, tools

- Repo: repo root (this folder), branch `main`, remote `origin` (GitHub). Push only when the user asks.
- **No `.venv` exists after the re-clone.** Create it: `py -3.12 -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt pytest`. Use Python 3.12: `cnsplots==0.8.0` does not install on 3.13. Pinned versions: scikit-learn 1.9.1, xgboost 3.4.1.
- Pipeline: `bash run_all.sh` runs `scripts/01`–`06`, `pytest tests` and both notebooks. Figures only: `python scripts/06_make_figures.py` (reads saved predictions and tables and fits no model, so it takes seconds).
- Paper: `paper/main.tex` plus `abstract, introduction, methods, results, discussion, appendix, references`.tex. `IEEEtran.cls` is not in the repo: compile on Overleaf, or add the class file locally. `main.tex` uses `\graphicspath{{figures/}{../figures/}}`. The last built `paper/main.pdf` is committed.
- Checker: `python paper/check_paper.py [--no-build]` from the repo root. It checks undefined refs and cites, overfull boxes, TODO markers, banned words in Results, overclaim words, code identifiers in prose, that every decimal number traces to `results/tables`, `results/logs/tuning.json`, `config.py` or `data/processed`, and the word count. This is an older version (a newer one was lost), so **0 ERROR is necessary but not sufficient**: still read the PDF.
- Working pattern (user's global rules): the main session plans and reviews. Delegate exploration to `code-scout` and scoped edits to `implementer` (give exact files, spec, acceptance criteria). Read every diff and every checker or test output yourself before accepting it.

---

## 2. Rules that apply to every edit

1. **Numbers:** every number comes from code output (`results/tables/*.csv`, `results/logs/tuning.json`, `config.py`, `data/processed`). A new statistic is written to a CSV in `results/tables/` by a script in the repo before it appears in the paper or slides. Never estimate, recall or invent a number. If the paper disagrees with the code output, stop and report it.
2. **Scope:** only RQ1 and RQ2. Ask before adding a technique (see HANDOFF.md §0, §12).
3. **Writing (week 9, Appendix C):**
   - Results follow claim → evidence → reference, with no interpretation.
   - Hedging matches the evidence: one dataset means "suggest" or "may". Never use demonstrate, prove, outperform or significant.
   - Label untested explanations as untested. No causal language from correlations.
   - Verify every citation against its source before writing it.
   - No code identifiers in prose. Library parameter names appear only in the appendix table (Table IV).
   - Use one term per concept.
4. **Captions:** the finding comes first. Then the panels, n, and the error-bar definition. Keep them short, with no stacked parenthetical asides.
5. **Figures:**
   - Width 183 mm (or 89 mm), 5–7 pt Arial, vector PDF for the paper and PNG for slides.
   - Labels are plain words (no column names, no "OOF" or "AP").
   - Colours: LR `#E69F00` orange; XGB `#0072B2` dark blue, dashed wherever both models are lines; churned `#CC79A7`; stayed `#999999` (all in `config.py`).
   - Figures must be readable in greyscale, and legends never cover data.
   - Use cnsplots for frame and style; matplotlib is allowed for extra elements.
6. **Defects:** when you find one defect, fix the whole class of it across paper, captions and slides. Do not ask permission to fix defects already listed here.
7. **Slides vs paper:** slides are visual-first, one message per slide, title = finding, minimal ML jargon, organised by the four items in Appendix B. The paper keeps full academic style.
8. **Diagrams:** do not propose a *workflow / pipeline* diagram unless asked. A draft `fig_workflow` exists outside the repo; do not add it. The *technique* visual for the slides is a separate item and needs a user decision (Q4 in Section 4.1).
9. **Reproducibility:** new paper figures go in `scripts/06_make_figures.py`, new EDA figures in a new `scripts/08_eda_figures.py`. Both use `config.py` constants and are added to `run_all.sh` and the README script-to-output map.

---

## 3. Verified current state

### 3.1 Project facts (verified against code and tables)
- **RQ1:** How much does XGBoost improve over logistic regression in predicting churn?
- **RQ2:** Does that advantage hold when the operating point (threshold or contact budget) changes?
- **Data:**
  - IBM Telco, 7,043 × 21, 19 predictors after dropping the ID, churn 26.54%.
  - 11 blank total-charges entries (all tenure 0, none churned) set to 0.
  - "No internet/phone service" merged into "No".
  - 22 exact duplicate rows kept.
  - Stratified 80/20 split, seed 42: train 5,634 (1,495 churners), test 1,409 (374).
- **Models:**
  - LR with L2 penalty; XGB with learning rate fixed at 0.05.
  - Both tuned on 5-fold log-loss with the same folds and no early stopping.
  - LR: 27 log-spaced values of C, selected C = 70.2.
  - XGB: 40 random configurations, selected 379 trees of depth 1. **Depth = 1 is the lower bound; 379 is near the upper bound of 400.**
  - Baselines: LR with C = 1, XGB library defaults. No resampling or class weights.
- **Evaluation:**
  - 10-fold OOF predictions on train are the main evidence (mean ± SD over folds); the test set is a check.
  - PR-AUC is primary, with ROC-AUC, log-loss, Brier and calibration alongside.
  - Δ > 0 means XGB is better.
  - Budgets top-k%: 10/20/30% in the table, a sweep from 5–50%; threshold 0.5 as reference.
  - Permutation importance on test. **No formal significance test was run.**
- **Key results:**
  - OOF Δ: PR-AUC +0.0068 (SD 0.0118, 8/10 folds), ROC-AUC +0.0036, log-loss +0.0048, Brier +0.0013 (6/10).
  - Test Δ PR-AUC +0.0399. On test, tuned LR (0.627) scored below LR with C = 1 (0.636).
  - Default XGB is worse than default LR on all metrics.
  - At threshold 0.5, XGB has higher precision and lower recall, and flags fewer customers (21.1% vs 22.5%).
  - At budgets, mean Δ recall is positive at 34/46 budgets and changes sign 10 times. The ±1 SD band includes 0 at 45/46 (exception k = 25%). The rule says "conditional", read as within noise.

### 3.2 Paper (as of `edda23a`)
- **Checker** (`--no-build`): 0 ERROR, 3 WARN (author name, email, dataset source TODOs), 1 REVIEW (compile skipped). Prose is 2,436 words; with captions, 2,726. About 270 words remain if captions count.
- **Figures:**
  - Fig. 1 = `fig1.pdf` (EDA, currently in Methodology).
  - Fig. 2 = `fig3.pdf` (ROC, PR, calibration, per-fold Δ).
  - Fig. 3 = `fig4.pdf` (threshold, budget sweep, confusion matrices).
  - Fig. 4 = `fig5.pdf` (permutation importance, tenure fit).
  - The old concept diagram (Fig. 2) and every sentence depending on it were removed.
- **Tables:**
  - Table I: threshold-free metrics.
  - Table II: operating points.
  - Table III: strengths and weaknesses, the week-9 matrix.
  - Table IV: hyperparameters, in the appendix.
- **Methods already states:** the search-range widening, depth at its minimum and trees near the limit, OOF optimism, that SD is not a CI, and that no formal test was run.
- **`06_make_figures.py` already has:** readable feature names, short axis labels, XGB dark blue and dashed (`restyle_xgb`), smaller confusion matrices, legends moved off data.

### 3.3 Known stale or wrong statements elsewhere (fix in Tier 3)
- `HANDOFF.md` §4.b says no best value sits on a bound after widening. This is false for depth (1 = bound).
- `HANDOFF.md` §9 says XGB colour `#56B4E9`. It is now `#0072B2`.
- `HANDOFF.md` §15 timeline and §13 deadline (30 Nov) are outdated.
- `config.py` line 36 comment says "Plain grid, 20 values". The grid actually has 27 values.
- `README.md` "Status" still lists `paper/` as remaining work.

---

## 4. Open issues

### 4.1 Blocking: ask the user in ONE message at session start
| # | Question | Blocks |
|---|---|---|
| Q1 | Author name, email, student ID (MSV), class (Lớp) | Paper title block, zip name `MSV_HoTen_Lop` |
| Q2 | Dataset URL, access date, licence | `data/raw/DATA_SOURCE.md`, Methods citation, a WARN |
| Q3 | Move Fig. 1 + the EDA paragraph from Methodology to a short "Data Exploration" subsection at the start of Results? | Paper layout |
| Q4 | Technique visual for the slides (lecturer requires a technique diagram): (a) concept diagram LR = weighted sum → sigmoid vs XGB = sum of stumps, no numbers; (b) the same with numbers computed by a repo script; (c) other | Slides block "technique" |
| Q5 | Run a formal test (R8)? If yes, which: DeLong on test ROC-AUC, or none and keep it as a limitation | Methods, Results, Limitations |

### 4.2 Paper defects to fix (no permission needed)
1. **Abstract:** the test gain +0.0399 is reported without the caveat. Add "on a test set with 374 churners", or move the number to Results only.
2. **Limitations (2):** "probably more for XGB" is unsupported. Either rephrase as "XGB had a larger search (40 configurations over 6 settings vs 27 values of one), so its selection optimism may be larger; we did not measure it", or delete.
3. **Limitations (6):** the claim "permutation importance is hard to read when predictors carry the same information" cites Breiman 2001. Verify that Breiman 2001 says this. If not, find a verified source (candidate to check, not to cite blindly: Strobl et al. 2008, *BMC Bioinformatics* 9:307, conditional variable importance) or rephrase without a citation as our own caveat.
4. **Table III:** every cell must be a measured result with an evidence reference. Replace "close to tuned" and "worse than LR" with numbers from Table I. Fix the awkward wrap in the "Recall at budgets" row.
5. **Table II:** align the Lift column, and check the Δ recall columns read clearly (Δ on the XGB row only).
6. **Related Work:** keep the three "However, …" endings (week 9 pattern) but vary the wording so it does not read as a template.
7. **Methods, technique explanation (brief's five questions):** what problem it solves, why it fits the RQs, what data it needs, how it works, what its outputs mean. Add a one-sentence definition of precision and recall. Expand "why it fits the RQs" by 1–2 sentences.
8. **Interpretations to keep labelled untested:** the shared additive structure explanation for the small gain; the collinearity explanation for LR's larger permutation drops. Any new EDA panel (E3, E4) may say "consistent with", never "explains".

---

## 5. Plan for today (time-boxed, with cut rules)

Slides carry more points than extra figures (Oral 10 + most of Visualisation 30). **Slides start no later than mid-afternoon regardless of figure progress.**

### Tier 1: paper must-haves (about 3 h)
| # | Task | Source / output | Done when |
|---|---|---|---|
| T1.1 | Fix paper defects 4.2 items 1–5, 7 | `paper/*.tex` | Checker 0 ERROR |
| T1.2 | **P1** dataset-profile table (booktabs): 3 numeric / 16 categorical predictors, missing per column (only total charges: 11), 22 duplicates, churn rate train/test | New script writes `results/tables/data_profile.csv`; table in Methods | Every number traces via the checker |
| T1.3 | **New Fig. 1** (`08_eda_figures.py` or `06`): a contract, b internet service, c **E1** churn rate vs tenure (monthly bins, 95% CI band, replaces the tenure histogram), d **E2** monthly charges by churn (KDE or violin, replaces payment method) | `data/processed/train.csv` → `figures/fig1.*`; any numbers quoted → CSV | Caption updated; payment-method and median-tenure sentences in text still traceable or removed |
| T1.4 | **R3** validation panel: OOF mean ± SD vs test value per metric (dumbbell). Message: "the test gain lies outside 1 SD of the fold spread; with 374 churners the test is one draw, not the headline". Label the second clause as interpretation. | `table1_threshold_free.csv` | Added as a panel (replace R1/ROC panel, see T1.5) |
| T1.5 | **R1** cumulative gains curve (% churners captured vs % contacted), both models, **replaces ROC panel (a)** of `fig3` | `oof_train.csv` → any quoted values → CSV | Results text about ROC overlap updated |

Cut rule: if T1.3–T1.5 are not done by early afternoon, keep the current figures, and finish T1.1–T1.2 plus whichever figure is closest to done.

### Tier 2: only if Tier 1 is done and slides are on track
- **R8** (only if Q5 = yes): DeLong on test ROC-AUC via `cns.rocplot(pairs=...)`. Name the test in Methods and the caption, and report it as a single-split check. Do not let a P value override the "within noise" reading. Do **not** run a paired test on the 10 folds as if they were independent.
- **E3** heatmap contract × internet service; **E4** association heatmap (Pearson for numeric, Cramér's V for categorical). Slides first, paper only if words allow.
- **R2** per-fold PR-AUC slopegraph; **R4** default → tuned dumbbell per model.
- **R6** simplify the threshold panel (recall only), or move it to slides.
- **R9** error analysis: the 5 most confident false positives and 5 most confident false negatives per model on test, chosen by a stated rule (highest p among y = 0, lowest p among y = 1). Label each with truth and p.
- **P2** total charges vs tenure scatter with the 11 blank rows highlighted; **P3** before/after merge of the "No internet service" level. Slides only.

### Tier 3: slides, docs, packaging (start by mid-afternoon)
1. **Slides (10 min, about 10–12 slides):**
   - Problem and RQs.
   - Data profiling and preparation (P1, P2).
   - EDA (Fig. 1, E3).
   - Technique explained visually (Q4).
   - RQ1 results and validation (Table I as a visual, R3).
   - RQ2 results (budget sweep, confusion matrices).
   - Explanation (importance, tenure).
   - Conclusion and limits.
   - Each slide title is a finding. Rehearse the Q&A lines in HANDOFF.md §14.
2. **Independent subagent audit** of paper and figures: print-size readability, greyscale, overlaps, caption–figure match, naming, float placement, reference order. Fix confirmed items.
3. **Docs:** fix the stale statements in 3.3; fill `DATA_SOURCE.md`; update README (new scripts, `check_paper.py`, Overleaf note for `IEEEtran.cls`, status).
4. **Package:** one zip `MSV_HoTen_Lop` with slides (PDF + source), paper (PDF + `.tex` + figures) and the repo (exclude `.venv`, include data and results).

Commit after every task above (one task = one commit, conventional message).

---

## 6. Verification protocol

After every paper or figure edit:
1. Regenerate the affected figures (`python scripts/06_make_figures.py` / `08_eda_figures.py`).
2. Run `python paper/check_paper.py --no-build`. Fix all ERROR and WARN except the author TODOs.
3. Compile (Overleaf or local `latexmk`) and **read the PDF page** you changed against Section 7.
4. If scripts in `src/` or `scripts/01–05b` changed, run `.venv\Scripts\python -m pytest tests` and check that `results/figure_captions.md` and the paper numbers still match the CSVs.
5. Commit.

In the final reply to the user, state what was checked (checker, pytest, PDF pages read) and what could not be checked.

---

## 7. Final checklist

**Paper**
- [ ] Checker: 0 ERROR; WARN resolved (author, email, dataset source filled); compiled log has no undefined refs or overfull boxes.
- [ ] Contribution–Method–Evidence: C1 → Table I + Fig. 2; C2 → Table II + Fig. 3b. No empty cell.
- [ ] Results: claim → evidence → reference. Discussion: finding → why → prior work → limitation → implication.
- [ ] Hedging matches evidence; untested explanations labelled; every citation verified against its source.
- [ ] Captions: finding first; panels, n, error-bar definition, any test named.
- [ ] Figures: 183/89 mm, 5–7 pt, vector, Okabe–Ito, greyscale-readable, no code names, legends off data.
- [ ] Limitations cover every threat Methods admits: imbalance, tuning-budget asymmetry, search bound, single split, no formal test (unless R8), duplicates, no cost model, correlated predictors.
- [ ] Abstract: five moves; every abstract number also in Results; test number caveated. Conclusion 3–5 sentences, no new results.
- [ ] Main text ≤ 3,000 words.

**Slides**
- [ ] Order: Problem and RQs → data profiling and preparation → EDA → technique visual → results and validation → conclusion and limits.
- [ ] One message per slide, title = finding, minimal jargon, fits 10 minutes.

**Reproducibility and submission**
- [ ] README: steps to reproduce every figure and table, dependencies, data source, how to compile the paper.
- [ ] `bash run_all.sh` passes in a fresh `.venv` (or state clearly which steps were not re-run).
- [ ] Everything committed (and pushed if the user asks).
- [ ] Zip `MSV_HoTen_Lop` with slides, paper and repo.

---

## Appendix A. Assignment brief and rubric (lecturer's PDF, summarised)

Course: Research Through Data Visualisation (FDA, NEU). Lecturer: Thai Hoa Ngo, MSc.

**Challenge: Explore, Understand, Explain.** Use a technique and evidence to answer your own questions, and make the method and findings understandable to a new audience. A question, a defensible process and a clear explanation matter more than technique complexity. "Show your understanding and how you made it, not just AI-generated content."

**Visualisation objectives:**
- Visual Design: appropriate, accurate, readable.
- Visual Evidence: patterns, comparisons, relationships.
- Visual Storytelling: visuals connected to the RQs.

**Visuals by stage:**
- Explore: distributions, scatter plots.
- Explain the technique: conceptual diagrams, worked examples.
- Validate: diagnostic plots.
- Communicate: comparison charts, annotated figures.

**Explaining the technique:** what problem it solves, why it fits the RQs, what data it needs, how it works in principle, what its outputs mean.

**Deliverables:**
1. Paper: IEEE style, ≤ 3,000 words main text (references and appendices excluded). Structure: Abstract and keywords, Introduction + Literature Review + RQs, Methodology, Results and visual evidence, Discussion and conclusion, References.
2. Slides: visual-first, for an examiner new to the technique.
3. Reproducible work: data or links, code, README with reproduction steps, dependencies, references.

**Rubric (100 points, final = total / 10):**
| Criterion | Points |
|---|---|
| RQs | 10 |
| Data, method, procedures, checks, justified conclusions | 15 |
| Correct understanding of the technique | 15 |
| Clear explanation for a new audience | 10 |
| Visual Design | 10 |
| Visual Evidence | 10 |
| Visual Storytelling | 10 |
| Academic Writing | 5 |
| Oral Presentation | 10 |
| Oral Defence incl. limitations | 5 |

## Appendix B. Lecturer feedback to the class (7 Dec)

- Submit one zip `MSV_HoTen_Lop` with at least slides, paper and project repo.
- Many students presented an ML/AI project instead of research through visualisation.
- Visualisation must cover:
  1. Data profiling and preparation.
  2. EDA.
  3. A technique diagram or architecture.
  4. Results, findings and model validation ("kiểm định mô hình").
- The talk is 10 minutes: choose only essential visuals. Talking fast or showing complex techniques the examiner cannot follow scores badly.
- Applied here: this governs the slides. The paper keeps full academic style but should also cover the four items.

## Appendix C. Week 9 writing and figure rules (reference)

Source: "Academic Visualisation & Research Communication", week 9 (Trong-Nghia Nguyen, PhD).

**C.1 Contribution and argument**
- Contribution type here: a new empirical finding.
- A paper is an argument (claim → evidence), not a chronology.
- Cite known methods rather than re-deriving them.
- Select results to support claims.

**C.2 Language**
- Hedging, strong → weak: demonstrates → shows → indicates → suggests → may.
- Tense: present for established knowledge; past for what we did and found.
- Numbers with units and uncertainty. One term per concept.
- Cite attributed claims, datasets and software (scikit-learn, XGBoost, Rashidi, F. (2026). cnsplots).
- Integrity: no fabrication, p-hacking, HARKing or cherry-picking. Disclose generative-AI use; the author stays responsible.

**C.3 Writing order and section patterns**
- Write in this order: Methods → Results → Discussion → Introduction + Related Work → Conclusion → Abstract + Title.
- Methods: data → preprocessing → method → baselines → setup. Include source, licence, n at each step, hyperparameters, seed, versions and limitations.
- Results: claim → evidence → reference. No "because", no "suggests".
- Discussion: build a strength–weakness matrix. Each paragraph: finding → why → prior work → limitation → implication.
- Introduction: context → known → gap → contribution. Related Work is organised by theme; each theme ends with "However, …".
- Conclusion: 3–5 sentences.
- Abstract: 5 moves. A good title states the finding.

**C.4 Figures and tables**
- Choosing a form: figure for patterns, table for exact values, diagram for processes.
- Tables: booktabs, units in header, statistic stated, title above.
- Captions: below the figure, with finding → panels → statistics → n and unit → error bars.
- Multi-panel order: samples → overall → comparison → errors and explanation.
- Size and style:
  - 89 or 183 mm wide, max height 170 mm.
  - Arial 5–7 pt, vector PDF.
  - No red–green, no rainbow.
  - Panel labels a, b, c.
- Seven principles:
  - Labels give variable + unit.
  - Captions stand alone.
  - Legends never cover data.
  - Annotate only what matters.
  - Bars start at 0, and compared panels share axes.
  - Show and name uncertainty.
  - Use a colour-blind-safe palette, with one object = one colour.
- Okabe–Ito palette: `#000000 #E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7`.

**C.5 cnsplots**
- Layout: `multipanel` in mm; `mp.panel()` sets axes size only; `placeholderplot` plans layout; `savefig` embeds fonts.
- Evaluation plots: `rocplot`, `precisionrecallplot`, `calibrationplot`, `confusionplot`, `forestplot`.
- Other plots: `slopeplot`, `heatmapplot`, `dumbbellplot`, distribution plots.
- Tests via `pairs=`:
  - boxplot/violin: Mann–Whitney U.
  - barplot: Welch's t.
  - `subject=`: paired t or Wilcoxon.
  - `rocplot`: DeLong.
  - Several pairs need `p_adjust=`.
  - Name the test and correction in the caption.
- "Pick the function from the claim, not from the catalogue."
