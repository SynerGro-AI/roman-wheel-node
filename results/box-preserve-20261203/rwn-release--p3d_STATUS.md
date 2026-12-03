# Phase 3d status (step 2: bigger calibration + test sets, full 6-judge panel)
Updated: 2026-10-21 17:32 MDT

## Done
- Items built (phase3/s2_data.py -> phase3/cache/step2/items.json, gitignored): calib = scifact_train350 350, scifact_train_unused 449,
  healthver_train 1,999; test = healthver_test 1,823 (internal), climatefever 1,500 (unanimous-vote pairs), scifact_dev 300.
- phase3/s2_judges.py (cap $215 = $220 - 5; billing errors stop with rc 3). factcheck: BillingError on HTTP 401/402/403/credit.
- Char-based estimate for everything: about $241, over the budget -> pilot to measure the real $/item, then size the sets.

- Pilot (80 HV/CF items x 6 judges): $1.82 = $0.0228/item (0.56x the char estimate). Spend now $95.45.
  Projection: SF J10 $4 + SF unused ~$21 + HV train ~$45 + CF ~$33 = ~$103 -> HV test gets the rest (~700 items) under $215.
- Local features (s2_features.py -> cache/step2/local.json) running, log p3d_features.log.

- Commits 0da35ff (builder, features, runner, billing stop) and 91a5db0 (s2_eval.py); smoke-tested on partial data.
- Runner relaunched as 4 shards x 12 workers (~340 calls/min). SF train350 J10 done.

## Running
- p3d_run.sh (log p3d_judges.log): SF train350 J10 -> SF unused -> HV train -> CF -> HV test in 300-item chunks -> SF dev J10.
  Stops at the $215 ledger cap (rc 2) or on a billing error (rc 3).

## Next
- s2_eval.py: CV node selection on calibration only, LTT at 1% / 2% (plus 5/10%), apply to test, CIs. Then docs, PR body.

## Watchdog 2026-10-21 23:09 MDT
- HV train shard 3 hung ~55 min (no ledger writes since 22:13; shards 0-2 finished). Killed it and the runner; relaunched as p3d_run_resume.sh
  (same steps minus the two finished SciFact ones, same caps/billing stop), log appended to p3d_judges.log. Spend $152.13, HV train 80 calls left.

## Watchdog 2026-10-22 00:06 MDT
- All 4 ClimateFever shards hung (ledger idle since 23:18, sockets open, no progress). Killed them and the runner; relaunched as
  p3d_run_resume2.sh (same steps, caps and billing stop, plus a stall guard that kills and reruns a step if the ledger is idle 12 min,
  up to 5 tries, rc 4 if it keeps stalling). Log appended to p3d_judges.log. Spend $156.34; CF 7,681 calls left (est. $51.74, projected $208 vs $215 cap).

## Watchdog 2026-10-22 04:11 MDT
- Box restarted ~03:29 and killed the run mid-ClimateFever (shard 3 had ~162 calls left) and wiped /tmp/rwnvenv. Rebuilt the venv
  (numpy, onnxruntime, tokenizers, matplotlib, pytest, -e .) and relaunched as p3d_run_resume3.sh (same steps minus HV train, same caps,
  billing stop and stall guard), log appended to p3d_judges.log. Spend $183.37; ledger writing again. Next: HV test chunks, then SF dev J10.

## Watchdog 2026-10-22 06:10 MDT
- Judge collection hit the $215 script cap (ledger $215.17) during HV test --limit 1500; shards hung after STOP. Background worker dispatched to stop them, run s2_eval, update docs/PR, push to phase3-scifact, and append a ## FINISHED section here.

## FINISHED 2026-10-22 06:32 MDT
- Certified coverage (LTT, δ=0.05, calibration 2,798 claims): **≤1% error: 0%; ≤2% error: 0%** (nothing certifiable; fail-closed NOT_SURE on every
  non-BLOCK claim, 0 accepts, 0 false accepts on all tests). Pre-registered protocol certifies nothing at 5%/10% either. Family supplement
  (10 configs × 20 margins, δ/200): only α=10% certifiable (bayes-logit [all], 4.5% calib coverage) -> HV test 7.0% cov, 4/106 err, 0 FA;
  SciFact dev 21.7% cov, 2/65 err, 1 FA; Climate-FEVER 9.5% cov, 15/142 err (10.6%, transfer, not covered), 0 FA.
- Full-coverage node (CV-selected bayes-hard [judges]) accuracy / false accepts of unsupported:
  HealthVer test (n=1,515 of 1,823; internal) 78.6% [76.6, 80.7] / 124 of 951 (8.2%); Climate-FEVER (n=1,500) 78.8% [76.7, 80.9] / 26 of 867 (1.7%);
  SciFact dev (n=300) 87.3% [83.3, 91.0] / 29 of 176 (9.7%). J1: 75.2/74.5/86.7%; J4: 75.8/74.3/90.0%.
- Final spend (phase3/cache/spend.jsonl): $216.5951 of $220 (SciFact dev J10 run after the cap under a $218 guard, +$1.38; 308 HV test pairs never judged).
- No xAI billing errors. Fixed overflow in evaluate.cp_upper (log space). Tests 163 passed, 2 skipped (hypothesis reinstalled in venv).
- Commit pushed to phase3-scifact: ba3aa96505939efa662b5fa19baf2bf4b071ccd9 (PR #3 body updated; not merged/tagged/published).
