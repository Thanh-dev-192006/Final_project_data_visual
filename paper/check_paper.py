#!/usr/bin/env python3
"""Automatic pre-delivery checks for the IEEE paper in this folder.

Run from the repository root:   python paper/check_paper.py
Options: --no-build (skip LaTeX compile), --limit 3000 (word limit)

Severity:
  ERROR  must be fixed before anything is delivered (exit code 1)
  WARN   probably a defect; fix or justify
  REVIEW needs a human/LLM read against the checklist printed at the end
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SECTIONS = ["abstract", "introduction", "methods", "results", "discussion"]
findings = []  # (severity, where, message)


def add(sev, where, msg):
    findings.append((sev, where, msg))


def read_tex(name):
    p = HERE / f"{name}.tex"
    if not p.exists():
        add("ERROR", name, "file missing")
        return ""
    s = p.read_text(encoding="utf-8")
    s = s.replace("\\%", "PCTSIGN")
    s = re.sub(r"%.*", "", s)
    return s.replace("PCTSIGN", "\\%")


def strip_floats(s):
    return re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", "", s, flags=re.S)


def prose(s):
    s = strip_floats(s)
    s = re.sub(r"\\cite\{[^}]*\}", "", s)
    s = re.sub(r"\$[^$]*\$", " x ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", s)
    return re.sub(r"[{}~\\]", " ", s)


def words(s):
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.,/%']*", s))


def captions(s):
    return [m.group(1) for m in re.finditer(r"\\caption\{(.*?)\}\s*\\label", s, flags=re.S)]


texts = {n: read_tex(n) for n in SECTIONS}
appendix = read_tex("appendix") if (HERE / "appendix.tex").exists() else ""
refs_tex = read_tex("references")
alltex = "\n".join(texts.values()) + appendix

# ------------------------------------------------------------------ 1. build
def check_build(skip):
    if skip:
        add("REVIEW", "build", "compile skipped (--no-build); compile in Overleaf and read the log")
        return
    if not shutil.which("latexmk"):
        add("REVIEW", "build", "latexmk not found; compile in Overleaf and check for errors and undefined references")
        return
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"], cwd=HERE,
                       capture_output=True, text=True)
    log = (HERE / "main.log").read_text(errors="ignore") if (HERE / "main.log").exists() else r.stdout
    if r.returncode != 0:
        add("ERROR", "build", "latexmk failed; see main.log")
    for m in re.finditer(r"(Citation|Reference) `([^']+)' .*undefined", log):
        add("ERROR", "build", f"undefined {m.group(1).lower()} {m.group(2)}")
    for m in re.finditer(r"Overfull \\hbox \(([\d.]+)pt", log):
        if float(m.group(1)) > 10:
            add("WARN", "build", f"overfull box {m.group(1)}pt (table or figure too wide?)")


# ------------------------------------------------------------------ 2. structure
def check_structure():
    labels = set(re.findall(r"\\label\{([^}]+)\}", alltex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", alltex))
    for l in sorted(labels - refs):
        add("WARN", "structure", f"label '{l}' is never referenced in the text")
    for l in sorted(refs - labels):
        add("ERROR", "structure", f"\\ref to undefined label '{l}'")
    cites = set()
    for c in re.findall(r"\\cite\{([^}]*)\}", alltex):
        cites.update(x.strip() for x in c.split(","))
    bib = set(re.findall(r"\\bibitem\{([^}]+)\}", refs_tex))
    for c in sorted(cites - bib):
        add("ERROR", "references", f"cited key '{c}' has no \\bibitem")
    for b in sorted(bib - cites):
        add("WARN", "references", f"\\bibitem '{b}' is never cited")
    for n in re.findall(r"TODO[^\n.]*", alltex + refs_tex + (HERE / "main.tex").read_text()):
        add("WARN", "todo", n.strip()[:90])
    main = (HERE / "main.tex").read_text()
    for need in ("\\input{abstract}", "\\input{introduction}", "\\input{methods}",
                 "\\input{results}", "\\input{discussion}", "\\input{references}"):
        if need not in main:
            add("ERROR", "main.tex", f"{need} missing")
    # figure files exist
    fig_dir = None
    for cand in (HERE / "figures", ROOT / "figures"):
        if cand.exists():
            fig_dir = cand
            break
    for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", alltex):
        name = Path(f).name
        if fig_dir is None or not (fig_dir / name).exists():
            add("WARN", "figures", f"{f} not found next to the paper (upload it to Overleaf)")
    # abstract rules (IEEE template)
    a = texts["abstract"]
    if re.search(r"\$|\\footnote|\\cite|\\ref", a):
        add("ERROR", "abstract", "abstract must not contain math, footnotes, citations or references")
    aw = words(prose(a))
    if aw > 250:
        add("WARN", "abstract", f"abstract has {aw} words (>250)")
    # section order sanity
    order = [re.findall(r"\\section\{([^}]+)\}", texts[n]) for n in SECTIONS]
    flat = [x for sub in order for x in sub]
    if flat[:1] != ["Introduction"] or "Conclusion" not in flat:
        add("WARN", "structure", f"unexpected section order: {flat}")


# ------------------------------------------------------------------ 3. style
RESULTS_BAN = r"\b(because|suggest\w*|therefore|may|might|likely|implies|imply|due to|explains?|reason)\b"
OVERCLAIM = r"\b(demonstrat\w+|prov(e|es|ed|ing)|establish\w*|clearly show\w*|significant\w*|outperform\w*|superior|dominat\w+)\b"


def sentences(s):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", s) if x.strip()]


def check_style():
    res = prose(texts["results"])
    for sen in sentences(res):
        m = re.search(RESULTS_BAN, sen, flags=re.I)
        if m:
            add("ERROR", "results", f"interpretive word '{m.group(0)}' in Results (week 9: no 'because/suggests' here): {sen[:110]}")
    for n in ("abstract", "introduction", "methods", "results", "discussion"):
        for sen in sentences(prose(texts[n])):
            m = re.search(OVERCLAIM, sen, flags=re.I)
            if m:
                add("WARN", n, f"possible overclaim/unsupported word '{m.group(0)}' (no formal test was run; hedge verbs must match evidence): {sen[:100]}")
    # code identifiers in prose
    for n in ("introduction", "methods", "results", "discussion"):
        body = strip_floats(texts[n])
        for m in re.finditer(r"\\texttt\{[^}]*\}|\\textit\{[^}]*\\_[^}]*\}", body):
            add("WARN", n, f"code-style identifier in prose: {m.group(0)} (describe in words; put names in the appendix table)")
    # attributed claims need a citation (week 9 cite-worthiness)
    for n in ("introduction", "discussion"):
        for sen in sentences(texts[n]):
            has_cite = "\\cite" in sen
            if re.search(r"\b(found that|concluded?|reported that|showed that|no evidence that|benchmarked)\b", sen) and not has_cite and "we " not in sen.lower():
                add("WARN", n, f"attributed claim without citation: {sen[:100]}")
            if has_cite and re.search(r"\b(because|due to|since)\b", sen):
                add("REVIEW", n, f"causal wording attached to a citation: verify the source says this: {sen[:100]}")
    # statements about 'all/every/never/always' in the paper need evidence
    for n in SECTIONS:
        for sen in sentences(prose(texts[n])):
            if re.search(r"\b(always|never|all folds|every fold|in all cases)\b", sen, flags=re.I):
                add("REVIEW", n, f"universal wording, check against the data: {sen[:100]}")


# ------------------------------------------------------------------ 4. numbers
def collect_numbers():
    vals = []
    for p in list((ROOT / "results" / "tables").glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                for c in row:
                    try:
                        vals.append(float(c))
                    except ValueError:
                        pass
    tj = ROOT / "results" / "logs" / "tuning.json"
    if tj.exists():
        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    yield from walk(v)
            elif isinstance(o, list):
                for v in o:
                    yield from walk(v)
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                yield float(o)
        vals += list(walk(json.loads(tj.read_text())))
    trp = ROOT / "data" / "processed" / "train.csv"
    if trp.exists():
        with open(trp, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        def is1(r):
            return str(r["Churn"]).strip() in ("1", "Yes", "1.0", "True")
        for col in ("Contract", "InternetService", "PaymentMethod"):
            groups = {}
            for r in rows:
                groups.setdefault(r[col], []).append(is1(r))
            vals += [sum(g) / len(g) for g in groups.values()]
        try:
            groups = {}
            for r in rows:
                groups.setdefault(r["InternetService"], []).append(float(r["MonthlyCharges"]))
            vals += [sum(g) / len(g) for g in groups.values()]
            xs = [float(r["tenure"]) for r in rows]
            ys = [float(r["TotalCharges"]) for r in rows]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
            vx = sum((a - mx) ** 2 for a in xs) ** 0.5
            vy = sum((b - my) ** 2 for b in ys) ** 0.5
            vals.append(cov / (vx * vy))
        except (KeyError, ValueError):
            pass
        for flag in (True, False):
            ten = sorted(float(r["tenure"]) for r in rows if is1(r) == flag)
            m = len(ten)
            vals.append((ten[m // 2] + ten[(m - 1) // 2]) / 2)
    cfg = ROOT / "config.py"
    if cfg.exists():
        vals += [float(x) for x in re.findall(r"(?<![\w.])\d+\.?\d*(?:e-?\d+)?", cfg.read_text())]
    return vals


def number_tokens(s):
    s = re.sub(r"\(Python[^)]*\)", " ", s)  # version numbers are checked against requirements.txt
    s = s.replace("\\pm", " ").replace("$", " ").replace("{,}", "")
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    return re.findall(r"\d+\.\d+", s)


def traceable(tok, vals):
    p = len(tok.split(".")[1])
    x = abs(float(tok))
    for v in vals:
        for cand in (abs(v), abs(v) * 100):
            if round(cand, p) == round(x, p):
                return True
            # tolerate rounding-direction differences in the last digit of means
            if abs(cand - x) <= 0.6 * 10 ** (-p):
                return True
    return False


def check_numbers():
    if not (ROOT / "results" / "tables").exists():
        add("WARN", "numbers", "results/tables not found: cannot trace numbers to data")
        return
    vals = collect_numbers()
    for n in ("abstract", "introduction", "methods", "results", "discussion"):
        for tok in sorted(set(number_tokens(texts[n]))):
            if not traceable(tok, vals):
                add("REVIEW", n, f"number {tok} not found in results/tables, tuning.json or config.py: derive it by hand or fix")
    # every abstract number must also appear in Results or Discussion PROSE (not only in tables)
    other = " ".join(number_tokens(strip_floats(texts["results"] + texts["discussion"])))
    for tok in sorted(set(number_tokens(texts["abstract"]))):
        if tok not in other.split():
            add("WARN", "abstract", f"abstract number {tok} does not appear in Results/Discussion prose (only in a table, or missing)")
    # facts recomputed from processed data
    tr, te = ROOT / "data" / "processed" / "train.csv", ROOT / "data" / "processed" / "test.csv"
    if tr.exists() and te.exists():
        def stats(p):
            with open(p, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            ch = sum(1 for r in rows if str(r["Churn"]).strip() in ("1", "Yes", "1.0", "True"))
            return len(rows), ch
        ntr, ctr = stats(tr)
        nte, cte = stats(te)
        flat = alltex.replace(",", "").replace("{,}", "")
        for label, val in (("train n", ntr), ("test n", nte), ("train churners", ctr), ("test churners", cte),
                           ("total n", ntr + nte)):
            if str(val) not in flat:
                add("ERROR", "numbers", f"{label} = {val} (from data/processed) not stated in the paper")
        rate = 100 * (ctr + cte) / (ntr + nte)
        if f"{rate:.2f}" not in flat:
            add("ERROR", "numbers", f"overall churn rate {rate:.2f}% not stated")
    req = ROOT / "requirements.txt"
    if req.exists():
        r = req.read_text()
        for name, ver in re.findall(r"(scikit-learn|XGBoost)\s+([0-9.]+)", alltex):
            if not re.search(rf"{re.escape(name)}\S*[=<>~]*\s*{re.escape(ver)}", r, flags=re.I):
                add("ERROR", "versions", f"{name} {ver} in the paper does not match requirements.txt")
    # config consistency
    cfg = ROOT / "config.py"
    if cfg.exists():
        c = cfg.read_text()
        def g(name):
            m = re.search(rf"^{name}\s*=\s*([^\s#]+)", c, flags=re.M)
            return m.group(1) if m else None
        checks = {
            "SEED": (g("SEED"), r"seed was {}"),
            "CV_FOLDS": (g("CV_FOLDS"), r"{}-fold stratified cross-validation"),
            "TUNE_CV_FOLDS": (g("TUNE_CV_FOLDS"), r"{}-fold stratified split"),
            "XGB_N_ITER": (g("XGB_N_ITER"), r"{} configurations"),
            "XGB_LEARNING_RATE": (g("XGB_LEARNING_RATE"), r"learning rate at {}"),
        }
        for k, (v, pat) in checks.items():
            if v and not re.search(pat.format(re.escape(v)), alltex):
                add("ERROR", "config", f"{k} = {v} in config.py does not match the Methods text")
        if g("TEST_SIZE") and f"{round(float(g('TEST_SIZE'))*100)}\\%" not in alltex:
            add("ERROR", "config", "TEST_SIZE does not match the Methods text")


# ------------------------------------------------------------------ 5. word count
def check_words(limit):
    body = sum(words(prose(texts[n])) for n in SECTIONS)
    caps = sum(words(re.sub(r"\$[^$]*\$", " x ", re.sub(r"\\[a-zA-Z]+", "", c)))
               for n in SECTIONS for c in captions(texts[n]))
    print(f"\nWord count: prose {body}, captions {caps}, prose+captions {body + caps} (limit {limit}, references and appendix excluded)")
    if body > limit:
        add("ERROR", "words", f"prose alone is {body} words (> {limit})")
    elif body + caps > limit:
        add("WARN", "words", f"prose+captions is {body + caps} words (> {limit}); confirm whether captions count")


# ------------------------------------------------------------------ 6. review-found defect classes
BODY_ORDER = ["abstract", "introduction", "methods", "results", "discussion"]


def section_text(n):
    return appendix if n == "appendix" else texts[n]


def cite_keys_in_order(s):
    keys = []
    for c in re.findall(r"\\cite\{([^}]*)\}", s):
        for k in (x.strip() for x in c.split(",")):
            if k and k not in keys:
                keys.append(k)
    return keys


def check_bib_order():
    ordered = []
    for n in BODY_ORDER + ["appendix"]:
        for k in cite_keys_in_order(section_text(n)):
            if k not in ordered:
                ordered.append(k)
    bib = re.findall(r"\\bibitem\{([^}]+)\}", refs_tex)
    actual = [k for k in bib if k in ordered]
    expected = [k for k in ordered if k in bib]
    if actual != expected:
        add("ERROR", "references", "bibliography is not in order of first citation (IEEE). Expected order: " + ", ".join(expected))


def check_placeholders():
    for n in BODY_ORDER + ["appendix"]:
        t = section_text(n)
        for m in re.finditer("[\u00ab\u00bb]|XXX|\\?\\?", t):
            line = t[:m.start()].count("\n") + 1
            add("ERROR", n, f"unfilled placeholder '{m.group(0)}' near line {line} (comments stripped, so approximate)")


def floats_with_labels(s):
    out = []
    for m in re.finditer(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", s, flags=re.S):
        lab = re.search(r"\\label\{([^}]+)\}", m.group(2))
        if lab:
            out.append((lab.group(1), m.start(), m.group(1), m.group(2)))
    return out


def check_float_placement():
    full = "\n".join(section_text(n) for n in BODY_ORDER + ["appendix"])
    for lab, start, _kind, _body in floats_with_labels(full):
        first = re.search(r"\\ref\{" + re.escape(lab) + r"\}", full)
        if first and start > first.start():
            add("WARN", "float", f"{lab}: define float before its first reference so it does not drift towards the end of the paper")
    main = (HERE / "main.tex").read_text(encoding="utf-8")
    i_ref, i_dis = main.find("\\input{references}"), main.find("\\input{discussion}")
    if i_ref != -1 and i_dis != -1 and i_ref < i_dis:
        add("ERROR", "main.tex", "\\input{references} comes before \\input{discussion}")


def check_appendix_heading():
    if re.search(r"\\appendix\b", appendix) and re.search(r"\\section\*\{[^}]*Appendix[^}]*\}", appendix, flags=re.I):
        add("WARN", "appendix", "both \\appendix and \\section*{...Appendix...} present (double heading)")


PROCESS_CLAIMS = r"before the test set|fixed in advance|chosen in advance|not used until|pre-registered"


def check_process_claims():
    for n in BODY_ORDER + ["appendix"]:
        for sen in sentences(prose(section_text(n))):
            m = re.search(PROCESS_CLAIMS, sen, flags=re.I)
            if m:
                add("REVIEW", n, f"unverifiable process claim '{m.group(0)}': confirm evidence exists (e.g. git history): {sen[:100]}")


def count_duplicate_rows():
    files = sorted((ROOT / "data" / "raw").glob("*.csv"))
    if not files:
        return None
    try:
        import pandas as pd
        df = pd.read_csv(files[0], dtype=str)
        df = df.drop(columns=[c for c in df.columns if c.lower() == "customerid"])
        return int(df.duplicated().sum())
    except ImportError:
        with open(files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        keep = [i for i, h in enumerate(rows[0]) if h.lower() != "customerid"]
        seen, dup = set(), 0
        for r in rows[1:]:
            key = tuple(r[i] for i in keep)
            dup += key in seen
            seen.add(key)
        return dup


def check_duplicates_claim():
    pat = r"no (row|rows|customer) (was|were) duplicated|no duplicate"
    if not re.search(pat, alltex, flags=re.I):
        return
    n_dup = count_duplicate_rows()
    if n_dup:
        add("ERROR", "data", f"paper says there are no duplicates but data/raw has {n_dup} exact duplicate rows after dropping customerID")


def check_caption_first_sentence():
    for n in BODY_ORDER + ["appendix"]:
        for lab, _start, kind, body in floats_with_labels(section_text(n)):
            m = re.search(r"\\caption\{(.*?)\}\s*\\label", body, flags=re.S)
            if not kind.startswith("figure") or not m:
                continue
            sens = sentences(re.sub(r"\\[a-zA-Z]+\*?", "", m.group(1)))
            first = sens[0] if sens else ""
            if re.match(r"\s*\(a\)", first) or re.match(r"\s*Panels?\b", first, flags=re.I) or words(first) < 6:
                add("WARN", n, f"figure {lab}: caption first sentence should state the finding (week 9), got: {first[:80]}")


CHECKLIST = """
MANUAL CHECKLIST (read the paper against each item; fix, then re-run this script)
 1. Contribution -> method -> evidence: every claim (C1, C2) has a Methods step and a Table/Fig in Results.
 2. Results = claim -> evidence -> reference. No interpretation, no 'because'. Numbers match Tables/Figs.
 3. Hedging verb matches the evidence (week 9): 'suggest/may' for weak evidence; never 'demonstrate/prove'.
 4. Every sentence that reports another paper's result has a citation, and the source really says it.
 5. Own explanations that were not tested are labelled as untested hypotheses.
 6. Figure captions: first sentence is the finding; panels, n, error-bar definition stated; table title above, figure caption below.
 7. One term per concept (e.g. 'operating point', 'budget', 'OOF'); tense: past for what was done, present for established knowledge.
 8. Numbers: units and uncertainty (mean +/- SD, n) wherever a mean is given.
 9. Limitations in Discussion cover every threat that Methods admits to (imbalance, tuning budget, single split, no test).
10. Code identifiers appear only for dataset columns; library names only in the appendix table.
11. Abstract: context, aim, method, result, implication; every number also in Results.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--limit", type=int, default=3000)
    a = ap.parse_args()
    check_build(a.no_build)
    check_structure()
    check_style()
    check_numbers()
    check_words(a.limit)
    check_bib_order()
    check_placeholders()
    check_float_placement()
    check_appendix_heading()
    check_process_claims()
    check_duplicates_claim()
    check_caption_first_sentence()
    order = {"ERROR": 0, "WARN": 1, "REVIEW": 2}
    for sev, where, msg in sorted(findings, key=lambda x: (order[x[0]], x[1])):
        print(f"[{sev}] {where}: {msg}")
    n_err = sum(1 for f in findings if f[0] == "ERROR")
    print(f"\n{n_err} ERROR, {sum(1 for f in findings if f[0]=='WARN')} WARN, {sum(1 for f in findings if f[0]=='REVIEW')} REVIEW")
    print(CHECKLIST)
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
