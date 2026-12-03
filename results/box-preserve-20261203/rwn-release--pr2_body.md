**Stacked on #1** (base `phase1-2-gate-benchmark`). Review/merge #1 first; this diff is only the correlation-aware work.

## What
- `DependenceLearner`: an append-only, replayable ledger of per-source correctness, with decay applied on replay (half_life 150).
  It computes pairwise decayed 2×2 tables, a G-test at p<0.01 and φ. `FrozenDependence` snapshots are logged in `ClaimTrace`, so `replay()` is exact.
- New opt-in bayes variants: **`ess`** (chosen), `tan` (Chow-Liu tree-augmented NB) and `stack` (online logistic stacking).
  Existing modes and variants are untouched.
- Three new dependence scenarios with exact joint-model oracles: `partial_corr`, `two_clusters`, `leader_switch`.
  The six standard scenarios are unchanged.
- `--suite dependence` writes to `results/dependence/` (20 seeds, CIs, ECE, paired comparisons, 3 charts).
- `phase3/`: the SciFact + local ONNX NLI + xAI judge plan and stubs. Nothing has been run on real data.

## Results (20 seeds, accuracy % ± 95% CI)
| Scenario | Ceiling | bayes-hard | **bayes-ess** | ess TA / FB | bayes-tan | bayes-stack | ess − hard, paired | ECE hard → ess |
|---|---|---|---|---|---|---|---|---|
| baseline | 92.4 | 92.2 ± 0.3 | **92.2 ± 0.3** | 92.3 / 92.1 | 92.2 ± 0.3 | 92.0 ± 0.3 | -0.00 ± 0.00 (0/19/1) | 0.011 → **0.011** |
| drift (drone goes bad at 1500) | 87.8 | 85.1 ± 0.3 | **85.1 ± 0.3** | 85.5 / 84.8 | 85.1 ± 0.3 | 85.5 ± 0.3 | +0.00 ± 0.00 (1/19/0) | 0.015 → **0.015** |
| bad majority | 86.1 | 85.7 ± 0.3 | **85.7 ± 0.3** | 85.9 / 85.5 | 85.7 ± 0.3 | 85.5 ± 0.3 | +0.00 ± 0.00 (0/20/0) | 0.017 → **0.017** |
| all noisy (8 weak sources) | 66.9 | 66.3 ± 0.5 | **66.3 ± 0.5** | 67.0 / 65.6 | 66.3 ± 0.5 | 65.3 ± 0.5 | -0.00 ± 0.01 (1/16/3) | 0.025 → **0.025** |
| cold start (first 50 claims) | 92.6 | 87.4 ± 2.0 | **87.4 ± 2.0** | 86.9 / 87.8 | 87.4 ± 2.0 | 86.9 ± 1.6 | +0.00 ± 0.00 (0/20/0) | 0.106 → **0.106** |
| copycats (3 copy a 65% leader) | 79.1 | 67.7 ± 0.3 | **79.0 ± 0.4** | 79.2 / 78.8 | 78.8 ± 0.4 | 78.1 ± 0.5 | +11.23 ± 0.33 (20/0/0) | 0.172 → **0.021** |
| partial correlation (latent shared call) (new) | 79.7 | 77.9 ± 0.3 | **78.3 ± 0.4** | 78.3 / 78.4 | 78.2 ± 0.3 | 78.3 ± 0.4 | +0.46 ± 0.29 (15/1/4) | 0.081 → **0.027** |
| two copy clusters (new) | 78.0 | 75.9 ± 0.4 | **77.7 ± 0.3** | 77.8 / 77.7 | 77.4 ± 0.3 | 77.1 ± 0.3 | +1.87 ± 0.24 (20/0/0) | 0.108 → **0.018** |
| copiers switch leader at 1500 (new) | 80.6 | 76.2 ± 0.6 | **79.5 ± 0.3** | 79.9 / 79.2 | 79.4 ± 0.3 | 79.0 ± 0.3 | +3.35 ± 0.43 (20/0/0) | 0.138 → **0.018** |

- **Copycats:** the gap to the ceiling went from **11.4 points to 0.1**, and ECE went from 0.172 to 0.021.
- **leader_switch:** the gap went from 4.4 to 1.1 points. Decay lets the learned dependence follow the switch.
- **two_clusters:** the gap went from 2.1 to 0.3 points.
- **partial_corr:** the gap only went from 1.8 to 1.4 points. The shared cause is *latent*, so pairwise statistics
  capture it only partly. Calibration still improves (0.081 to 0.027).
- **Remaining limits:** dependence must be learned, so a cluster costs a few hundred claims before it is discounted
  (cold start can't benefit). Pairwise φ approximates higher-order structure. The combiners use hard votes only.


**Why ESS:** it has the best accuracy and the best ECE on all four dependence scenarios. It beats TAN with significant paired differences on
copycats (−0.17) and two_clusters (−0.37), and it reduces exactly to `hard` when there are no significant pairs.
`stack` was rejected: it loses 1.0 point on all_noisy.

## Verification (local; GitHub Actions is blocked by the account billing lock)
- `pytest`: 147 passed on 3.13, including `RWN_FULL_BENCH=1` full byte checks.
- `--check results` (standard) and `--suite dependence --check results/dependence` both report IDENTICAL on Python 3.9, 3.12 and 3.13.
  The dependence code uses `math.fsum`, because 3.12 changed builtin float `sum()`.
- No secrets are in the diff. Phase 3 caches and data are gitignored.

