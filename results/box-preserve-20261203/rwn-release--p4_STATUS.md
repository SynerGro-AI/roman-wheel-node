# Phase 4 status (Roman Wheel Node shadow mode + fresh-set certification)
Times are America/Edmonton (MDT). Detached jobs: p4_run.sh-fast (paid judges, cap $315 of $320), p4_after.sh (panel eval
after judging), p4_finish.sh (commit aggregates, push phase4-shadow, refresh PR #4 body). Resume: rerun p4_run.sh-fast
(judge caches keep progress), then p4_after.sh / p4_finish.sh.
- 2026-10-22 08:33 MDT: fresh sets built (phase3/cache/phase4/items.json, internal, gitignored): hv_test_unjudged 308, covidfact 4086, hv_dev 1917.
- 08:33 MDT: paid judge run started (p4_run.sh): HealthVer test unjudged first (done 08:44, $216.60 -> $223.68), then COVID-Fact.
- 08:42 MDT: policy rwn-policy-4.0.0 exported (sha256 254804f8...); panel profile reproduces Phase 3e exactly.
- 08:54 MDT: local features for all 6,311 fresh items done (phase3/cache/phase4/local.json).
- 09:10 MDT: local-only shadow run 'local' done (zero API): 633/6311 accepted, precision 67.8%, not certified at any level.
- 09:15 MDT: 'local-lite' done: 393 accepted, precision 62.6%, not certified.
- 09:17 MDT: code + local results pushed to phase4-shadow (c00e88f, 4cf1e5b); draft PRs roman-wheel-node#4 and Seraphina.AGIv1.0.8#5 open.
- 09:33 MDT: judge run switched to p4_run.sh-fast (8 shards x 16 workers, 600-item steps) after COVID-Fact 900 (calls in flight at the switch: billed, unrecorded, cents).
- 2026-10-22 10:20 MDT: judge run ended: === 2026-10-22 09:33:41 MDT --ds covidfact --limit 1200 (try 1)
- 2026-10-22 10:20 MDT: panel (frozen Phase 3e rule, cached judges only) shadow run finished rc=0 -> results/phase4/fresh_panel.txt
- 2026-10-22 10:21 MDT: panel results committed a389c62, pushed to phase4-shadow, PR #4 body updated. PHASE 4 RUN COMPLETE.
## judge run (p4_run.sh)
- 2026-10-22 10:19:48 MDT: CAP REACHED during --ds covidfact --limit 4086 (stopped at $315) - judge run complete
- spend so far: $315.88 of $320 cap (runner stops at $315)
- 2026-10-24 13:31 MDT: ONE user-approved xAI call (PR #6 plan-grok test fixture, `plan-grok build a parser`, grok-4-latest served as grok-4.3): $0.0012281 (12,281,000 ticks). Ledger total 315.87635155 -> $315.87757965 of $320 cap. Not appended to roman-wheel-node/phase3/cache/spend.jsonl (that tree is read-only for agents).
