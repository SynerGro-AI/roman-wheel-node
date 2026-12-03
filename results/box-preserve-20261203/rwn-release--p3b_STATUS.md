# Phase 3b status: FINISHED
Updated: 2026-10-21 16:20 MDT

All work is done. Nothing is running. No further API calls.
- Final commit f70cc79 on phase3-scifact, pushed; PR #3 body updated (https://github.com/SynerGro-AI/roman-wheel-node/pull/3). Not merged, tagged or published.
- Tests: 162 passed, 2 skipped (PYTHONPATH=src).
- Spend: $80.82 of $100 (phase3/cache/spend.jsonl).
- Results: results/phase3/RESULTS.md, scifact.txt/json, charts (accuracy, false_accept, correlation, risk_coverage).
- SAFETY.md: section a (guarantees by construction mapped to tests) and section b (measured bounds and caveats).
- Headline: rv3 node 87.3% [83.3, 91.0] (<90%, ties the best judges), false accepts 29 -> 12/176 (p<0.0001); gold 91.3%;
  selective gold 0/56 errors (UB 5.21%); LTT <=1% not certifiable with 350 train claims (abstains).
