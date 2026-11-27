# Project context

Master context for this project is in @HANDOFF.md. Read it before working. It is revisable: challenge anything that looks wrong, discuss, then record accepted changes in its changelog (section 17).

Reply to the user in Vietnamese; code, comments, README and paper text in English.

# Paper delivery protocol (mandatory, applies to every session)

Never hand over any paper text, and never answer "done", before this loop has finished without errors. Do the loop yourself; do not wait for the user to point out defects.

1. Run `python paper/check_paper.py` from the repo root. Fix every ERROR and WARN (except the author-owned TODOs), and re-run until it reports 0 ERROR. For every REVIEW line, check by hand against `results/` and `data/`.
2. Read the whole paper once as a skeptical reviewer (compiled PDF or the .tex files, not memory) and go through the MANUAL CHECKLIST printed at the end of the script, including the week-9 rules in the project doc `claude/quy_tac_viet_report.md`. Fix what you find, then go back to step 1.
3. Any claim attributed to another paper must be verified against the source page itself (abstract or full text) before it is written. If the source cannot be opened, do not write the claim.
4. Any number not produced by `results/tables`, `results/logs/tuning.json`, `config.py` or `data/processed` must be recomputed from the data and stated with its method, or removed.
5. When the user reports a defect: fix it, then find the class of defect (grep the whole paper for the same pattern), fix every instance, and add a rule to `check_paper.py` if a script can catch it. Do not ask permission to fix a defect that has already been pointed out.
6. In the final reply, say what the checks covered and what could not be checked (for example, citations that still need the user's input).
