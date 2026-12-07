#!/usr/bin/env python3
"""Strict tracer: every decimal number in the paper text must appear in a results table,
tuning.json or config.py (as-is or as a percentage).  Exit 1 if any is untraced.

Run from anywhere:  python paper/trace_numbers.py [--verbose]
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SECTIONS = ["abstract", "introduction", "methods", "results", "discussion", "appendix"]


def blank(m):
    """Replace a match by spaces, keeping newlines so line numbers stay valid."""
    return re.sub(r"[^\n]", " ", m.group(0))


STRIP = [
    r"\\cite\{[^}]*\}", r"\\ref\{[^}]*\}", r"\\label\{[^}]*\}", r"\\url\{[^}]*\}",
    r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}",
    r"\\setlength\s*\{[^}]*\}\s*\{[^}]*\}", r"\\setlength\S*",
    r"\\vspace\*?\{[^}]*\}", r"\\resizebox\s*\{[^}]*\}\s*\{[^}]*\}",
    r"[pmb]\{[^}]*\}", r"\(Python[^)]*\)",
]


def read_tex(name):
    p = HERE / f"{name}.tex"
    if not p.exists():
        return ""
    s = p.read_text(encoding="utf-8").replace("\\%", "PCTSIGN")
    s = re.sub(r"%.*", "", s).replace("PCTSIGN", "\\%")
    for pat in STRIP:
        s = re.sub(pat, blank, s)
    return re.sub(r"\{,\}", "   ", s)


def collect_sources():
    vals = []  # (value, source name)
    for p in sorted((ROOT / "results" / "tables").glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                for c in row:
                    try:
                        vals.append((float(c), p.name))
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
        vals += [(v, "tuning.json") for v in walk(json.loads(tj.read_text(encoding="utf-8")))]
    cfg = ROOT / "config.py"
    if cfg.exists():
        vals += [(float(x), "config.py")
                 for x in re.findall(r"(?<![\w.])\d+\.?\d*(?:e-?\d+)?", cfg.read_text(encoding="utf-8"))]
    return vals


def match(tok, vals):
    p = len(tok.split(".")[1])
    x = abs(float(tok))
    for v, src in vals:
        a = abs(v)
        for cand in (a, 100 * a):
            if abs(round(cand, p) - x) < 1e-9 or f"{cand:.{p}f}" == f"{x:.{p}f}":
                return src
    return None


def load_whitelist():
    wl = {}
    p = HERE / "trace_whitelist.txt"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            body, _, why = line.partition("#")
            if body.strip() and not line.lstrip().startswith("#"):
                wl[body.strip()] = why.strip()
    return wl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    vals = collect_sources()
    wl = load_whitelist()
    untraced = traced = 0
    for n in SECTIONS:
        text = read_tex(n)
        for ln, line in enumerate(text.splitlines(), 1):
            for m in re.finditer(r"\d+\.\d+", line):
                tok = m.group(0)
                ctx = line[max(0, m.start() - 30): m.end() + 30].strip()
                src = match(tok, vals)
                if src:
                    traced += 1
                    if a.verbose:
                        print(f"OK {tok} <- {src}")
                elif tok in wl:
                    traced += 1
                    print(f"WHITELISTED {n}.tex:{ln}: {tok}  # {wl[tok]}")
                else:
                    untraced += 1
                    print(f"UNTRACED {n}.tex:{ln}: {tok}  | {ctx[:60]}")
    print(f"{untraced} untraced, {traced} traced")
    return 1 if untraced else 0


if __name__ == "__main__":
    sys.exit(main())
