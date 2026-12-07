#!/usr/bin/env bash
# Pre-delivery audit of the paper.  Run from anywhere:  bash scripts/audit.sh
cd "$(dirname "$0")/.." || exit 1

PAPER_DIR="paper"
[ ! -d "$PAPER_DIR" ] && [ -d "../paper" ] && PAPER_DIR="../paper"

TECTONIC="${TECTONIC:-$HOME/tools/tectonic/tectonic.exe}"
if [ -x ".venv/Scripts/python" ]; then PY=".venv/Scripts/python"
elif [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"
else PY="python"; fi

mkdir -p "$PAPER_DIR/build"
declare -a NAMES RESULTS
fails=0
record() { # name status
  NAMES+=("$1"); RESULTS+=("$2")
  if [ "$2" = "PASS" ]; then echo "[PASS] $1"; else echo "[FAIL] $1: $3"; fails=$((fails+1)); fi
}

# ---- 1. compile + log
echo "== 1. Compile"
reason=""
# Remove the previous build so a failed compile can never leave a stale PDF for the page check.
rm -f "$PAPER_DIR/build/main.pdf" "$PAPER_DIR/build/main.log"
if [ -x "$TECTONIC" ] || command -v "$TECTONIC" >/dev/null 2>&1; then
  (cd "$PAPER_DIR" && "$TECTONIC" -X compile main.tex --outdir build --keep-logs) > "$PAPER_DIR/build/compile_stdout.txt" 2>&1
  rc=$?
elif command -v latexmk >/dev/null 2>&1; then
  (cd "$PAPER_DIR" && latexmk -pdf -interaction=nonstopmode -outdir=build main.tex) > "$PAPER_DIR/build/compile_stdout.txt" 2>&1
  rc=$?
else
  rc=127; reason="neither tectonic nor latexmk found"
fi
[ $rc -ne 0 ] && reason="${reason:-compiler exit code $rc}"
LOG="$PAPER_DIR/build/main.log"
bad=""
if [ -f "$LOG" ]; then
  bad=$( {
    grep -n '^!' "$LOG"
    grep -nE 'Citation .* undefined|Reference .* undefined|There were undefined references' "$LOG"
    grep -n 'Float too large' "$LOG"
    grep -E 'Overfull \\hbox \(' "$LOG" | awk '{ s=$0; sub(/.*Overfull \\hbox \(/,"",s); sub(/pt.*/,"",s); if (s+0 > 1.0) print $0 }'
  } )
  nunder=$(grep -c 'Underfull \\[hv]box' "$LOG")
  echo "INFO: $nunder underfull box warnings (not failing)"
else
  [ -z "$reason" ] && reason="main.log not produced"
fi
if [ -n "$bad" ]; then
  echo "$bad" | head -20
  reason="${reason:+$reason; }log problems ($(echo "$bad" | wc -l) lines)"
fi
if [ -n "$reason" ]; then record "Compile" FAIL "$reason"; tail -5 "$PAPER_DIR/build/compile_stdout.txt"; else record "Compile" PASS; fi

# ---- 2. checker
echo "== 2. Checker"
"$PY" "$PAPER_DIR/check_paper.py" --no-build > "$PAPER_DIR/build/check_paper.txt" 2>&1
rc=$?
grep -E '^(\[ERROR\]|\[WARN\]|\[REVIEW\]|Word count:)' "$PAPER_DIR/build/check_paper.txt"
if [ $rc -ne 0 ]; then record "Checker" FAIL "check_paper.py exit $rc"; else record "Checker" PASS; fi

# ---- 3. words
echo "== 3. Words"
wline=$(grep '^Word count:' "$PAPER_DIR/build/check_paper.txt")
prose=$(echo "$wline" | sed -n 's/.*prose \([0-9]*\),.*/\1/p')
total=$(echo "$wline" | sed -n 's/.*prose+captions \([0-9]*\).*/\1/p')
if [ -z "$total" ]; then record "Words" FAIL "could not parse word count"
else
  echo "prose=$prose prose+captions=$total (limit 3000)"
  if [ "$total" -gt 3000 ]; then record "Words" FAIL "prose+captions $total > 3000"; else record "Words" PASS; fi
fi

# ---- 4. numbers
echo "== 4. Numbers"
"$PY" "$PAPER_DIR/trace_numbers.py"
if [ $? -ne 0 ]; then record "Numbers" FAIL "untraced numbers (see above)"; else record "Numbers" PASS; fi

# ---- 5. pages
echo "== 5. Pages"
if "$PY" "$PAPER_DIR/render_pages.py" "$PAPER_DIR/build/main.pdf" "$PAPER_DIR/build/pages" 150; then
  echo "pages dir: $PAPER_DIR/build/pages"; record "Pages" PASS
else record "Pages" FAIL "render_pages.py failed"; fi

# ---- summary
echo
echo "==== SUMMARY ===="
for i in "${!NAMES[@]}"; do printf '%-10s %s\n' "${NAMES[$i]}" "${RESULTS[$i]}"; done
if [ $fails -eq 0 ]; then echo "AUDIT PASSED"; exit 0; else echo "AUDIT FAILED ($fails steps)"; exit 1; fi
