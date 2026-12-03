# Roman Wheel Node 1.0.0

First packaged release. Roman Wheel Node is an exact-copy gate plus learned, append-only Bayesian source
weighting for filtering agent claims. Pure Python 3.9+, zero dependencies, MIT licensed.

## Highlights
- **`mode="bayes"`**: `eff` is the posterior P(true), built by summing reliability-weighted log-likelihood ratios.
  Sources that are usually wrong are inverted automatically, and coin-flip sources count for nothing.
- **Learned ACCEPT threshold** (`ThresholdLearner`): an append-only `(eff, truth)` ledger with decay.
- **Append-only ledgers everywhere**: state is rebuilt by replay, so it is auditable and deterministic.
  Forgetting (`half_life=150`) is applied on replay and never deletes anything.
- **Backward compatible**: the geomean/product paths are bit-identical to v2, and the six original reference calls are unchanged.

## Benchmark (5 seeds, mean ± 95% CI; the ceiling is the Bayes-optimal oracle)
| Scenario | Ceiling | bayes-hard | best other |
|---|---|---|---|
| baseline | 92.5% | **92.1% ± 1.2** (accepts 92.3% of true claims, blocks 92.0% of false ones) | 88.0% (v2 flip+decay) |
| drift | 87.6% | **84.5% ± 0.8** | 81.1% |
| bad majority | 86.0% | **85.6% ± 0.8** | 81.1% |
| 8 weak 58% sources | 66.9% | **66.1% ± 1.6** | 64.8% |
| cold start (50 claims) | 92.5% | 84.4% ± 4.8 | 84.8% ± 4.5 |
| copycats (correlated sources) | 78.9% | 68.0% (71.6% with the learned threshold) | 68.6% |

Known limit: the combiner assumes sources are independent, so sources that copy each other are over-counted
(see copycats). The 8-weak-source ceiling (~67%) is an information limit, not a tuning problem.

## Install
`pip install "git+https://github.com/SynerGro-AI/roman-wheel-node@v1.0.0"` (not published to PyPI).

58 unit tests; CI runs Python 3.9–3.13.
