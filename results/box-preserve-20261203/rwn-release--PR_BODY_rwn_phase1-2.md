## Summary

This PR adds Phase 1 (a non-bypassable claim gate) and Phase 2 (a reproducible synthetic benchmark). `core.py` is unchanged, so every 1.0.0 call gives identical results. Not tagged and not released; the CHANGELOG proposes **1.1.0**.

> **CI note:** GitHub Actions can't start on this account (billing lock). The workflow was updated, but every check below was run **locally**:
> - `python -m pytest -q` gives **107 passed, 1 skipped** on Python **3.9.25, 3.12 and 3.13.5**.
> - The skipped test is the full-benchmark check, which runs only with `RWN_FULL_BENCH=1`. It passes (byte-identical to `results/`).
> - The sdist and wheel build and include `trace.py` and `bench/`.

## Phase 1: `roman_wheel_node.trace`
- **`ClaimTrace.submit()` is the only way into context.** Every call goes through `roman_wheel_node`.
  - `Claim` uses a private construction token, frozen slots and a read-only `scores` mapping, and can't be pickled into new objects.
  - The trace has no append, insert or remove, and `context()` returns a tuple.
- **Zero-propagation.** `a` must be exactly 1. `a = 0`, BLOCK and exact-zero scores never enter. A claim whose parent is not an admitted claim *of this trace* is evaluated with `a = 0`; that covers blocked, unknown, forged or foreign parents, checked by identity.
- **Containment.** A blocked id behaves exactly like one that never existed. HEDGE is admitted only with `allow_hedge=True`.
- **Hash-chained, append-only JSONL audit log** with the full audit tuple: inputs, reliabilities, cut-off, eff, opcode, status, parent ids and timestamp.
  - An optional HMAC key makes the chain keyed.
  - `replay()` verifies the chain *and* recomputes every decision from its logged inputs.
  - `verify()` also compares the in-memory claims with the log, and a trace refuses to resume from a log that doesn't verify.
- **Tests:**
  - Bypass attempts all fail: direct construction, mutation, deletion, pickling, appending a raw string, forged `Claim` objects (even built with the private token), claims from another trace, and injection into private lists (caught by `verify`).
  - Log tampering is detected: edits, deletes, reorders, garbage lines, a forged record with a recomputed hash but an inconsistent decision, and a forged record under HMAC.
  - Also covered: zero-propagation across generations, clamping, geomean vs product, and resuming from a log.
  - Hypothesis property tests plus a seeded fuzz loop.
- **Threat model** (in the README): this is an API-level guarantee. In-process Python can reach private state, and that is caught by `verify()` and the parent identity checks. Anchor `head()` externally to detect a full rewrite of an unkeyed log.

## Phase 2: `roman_wheel_node.bench`
- **Generator:** `python -m roman_wheel_node.bench.generator --list | --scenario K --seed S [--n N] [--out f.jsonl]`. The module is documented, and its six standard scenarios are `baseline`, `drift`, `bad_majority`, `all_noisy`, `cold_start` and `copycats`. Seeds 0–4 reproduce the 1.0.0 streams exactly.
- **Runner:** `python -m roman_wheel_node.bench --seeds 20`.
  - 13 policies, 95% Student-t CIs over 20 seeds, and a Bayes-optimal ceiling from ≥200k claims.
  - Calibration: learned-reliability error and ECE/Brier of eff.
  - Paired product-vs-geomean comparisons on identical streams.
  - Charts are written to `results/`.
- **Reproducibility:** `benchmark.json` and `benchmark.txt` are byte-identical across runs, worker counts and Python 3.9/3.12/3.13. Use `--check results` or `RWN_FULL_BENCH=1 pytest`, and the default test run re-derives a subset of the committed per-seed numbers.

### Headline (20 seeds, accuracy % ± 95% CI)
| Scenario | Ceiling | static geomean | v2 flip+decay | **bayes-hard** (TA / FB) | bayes-hard+thr |
|---|---|---|---|---|---|
| baseline | 92.4 | 69.5 ± 0.5 | 88.3 ± 0.3 | **92.2 ± 0.3** (92.3 / 92.1) | 92.0 ± 0.3 |
| drift | 87.8 | 65.0 ± 0.3 | 81.7 ± 0.4 | **85.1 ± 0.3** (85.5 / 84.8) | 84.9 ± 0.3 |
| bad majority | 86.1 | 42.4 ± 0.4 | 81.4 ± 0.4 | **85.7 ± 0.3** (85.9 / 85.5) | 85.4 ± 0.3 |
| all noisy (8 × 58%) | 66.9 | 65.1 ± 0.5 | 64.2 ± 0.5 | **66.3 ± 0.5** (67.0 / 65.6) | 66.1 ± 0.5 |
| cold start (50) | 92.6 | 69.8 ± 2.3 | 82.9 ± 2.7 | **87.4 ± 2.0** (86.9 / 87.8) | 87.2 ± 2.2 |
| copycats | 79.1 | 65.8 ± 0.4 | 68.4 ± 0.3 | 67.7 ± 0.3 (67.8 / 67.7) | **71.6 ± 0.5** |

TA is the share of true claims accepted; FB is the share of false claims blocked. Only the baseline can reach 90%; every other ceiling is below 90%.

**Product vs geomean:** with the fixed bands, product mode is broken. It accepts 2.4% of true claims on baseline and loses by 12–22 points in most scenarios. When both use a learned threshold the gap mostly closes (within ±0.8 points, except cold start where geomean is +11.9). Geomean is equal or better in 5 of 6 scenarios. Recommendation: keep geomean or bayes as the default.

**Calibration:**
- Learned-reliability error |r − true| is about 0.02 (half_life 150).
- Under drift, decay keeps it at 0.021 at the end of the run, against 0.102 with no decay.
- bayes-hard ECE is 0.011–0.025 with independent sources, matching the oracle, but 0.17 on copycats (over-confident because it double-counts correlated sources).
- Geomean eff is not a probability (ECE 0.09–0.20).

## Phase 3 (proposed, not in this PR)
Evaluate on a real agent with real claims and ground truth. The node's ceiling is set by real source quality, and these synthetic numbers say nothing about that.

1. **Recommended first: fact verification with gold labels.** Use FEVER (dev) or SciFact as the claim set.
   - Sources: a local NLI model (e.g. DeBERTa-v3-MNLI) over retrieved evidence, BM25/embedding evidence overlap, and 1–3 LLM judges.
   - `a`: whether the cited evidence passage exists verbatim (hash) in the corpus.
   - Feedback: the gold labels. Metrics: the same as Phase 2, plus cost.
2. **Then: a coding agent.** Use SWE-bench Lite or Verified.
   - Claim: "this patch fixes the issue". `a` is the patch hash plus a reproducible build.
   - Sources: visible tests, lint/type checks, an LLM reviewer. Truth: the hidden tests.
- **API key:** not strictly needed for (1) with local models only, but the box is CPU-only, which is slow for NLI and impractical for local LLM judges. Frontier LLM judges need one API key (e.g. xAI, matching Seraphina's `SERAPHINA_GROK_API_KEY` hook). (2) needs Docker plus an LLM key for the agent itself.
- **Expect the copycats problem in practice.** Several LLM judges are correlated sources. Phase 3 should measure the correlation between judges and probably add correlation-aware fusion first, since the Phase 2 copycats result shows a gap of about 11 points.
