# roman-wheel-node 1.2.0

```
pip install roman-wheel-node==1.2.0
```

Requires Python ≥ 3.9. First release since 1.0.0 (1.1.0 was never published). Full list: `CHANGELOG.md`.

## Main changes

- **Shipped policy `rwn-policy-4.3.0`: free, local profiles only.** `local` (default; DeBERTa-v3-base NLI + overlap)
  and `local-lite` (ONNX DeBERTa-v3-small + overlap), fitted only on SciFact train (claims CC BY 4.0, abstracts
  ODC-By 1.0; see `DATA_LICENSES.md`). **No xAI/Grok or other hosted-model output is used in any shipped weight, and
  the package makes no API calls.** The paid judge panel, all xAI code paths and every earlier policy (4.0.0 to 4.2.0,
  never published) are removed.
- **Fit your own policy:** `roman_wheel_node.fit` (`python -m roman_wheel_node.fit labels.jsonl -o my-policy.json`)
  turns your labelled (claim, evidence, label) JSONL into a frozen, sha256-pinned policy with the same method as the
  shipped one. Local sources only; deterministic.
- `rwn-fp2` exact-copy fingerprint is the gate in every profile.
- Shadow mode (`ShadowRunner` / `FrozenNode`), hash-chained audit trace with `replay()`, NOT_SURE outcome,
  correlation-aware combining (`DependenceLearner`, `variant="ess"`), synthetic benchmark suite.
- New `roman-wheel-node` console script with `--help`, `--version` and a demo. Bad arguments exit with code 2.
- The version is defined in one place (`_version.py`). The code passes `ruff` cleanly, the test suite passes under
  `pytest -W error`, and the sdist includes the tests.

## Measured: policy 4.3.0 on held-out SciFact dev (n = 300)

| Profile | ACCEPTs | False | Precision | Supported claims accepted | Handled correctly (NOT_SURE = reject) |
|---|---|---|---|---|---|
| `local` (default) | 58 | 6 | 89.7% | 41.9% | 74.0% |
| `local-lite` | 16 | 1 | 93.8% | 12.1% | 63.3% |

- **No certificate.** Neither profile is certified at 10%, 5%, 2% or 1% (Learn-Then-Test, δ = 0.05, out-of-fold on
  SciFact train). Treat ACCEPT as "passed a calibrated local check", not as "true".
- A fresh-set run is planned but has not been done yet. Numbers from earlier research fits and from the withdrawn
  policies are not part of this release.

## Verification (this build)

- Tests in the repository: 248 passed, 2 skipped (full benchmark, needs `RWN_FULL_BENCH=1`); with it set, 250 passed.
  All runs used `-W error`.
- Tests from the sdist against the installed wheel: 206 passed, 14 skipped, each skip with a stated reason, on
  Python 3.13.5 and 3.9.25.
- `ruff check .` is clean. `twine check --strict` passed. The build log has 0 warnings.

## Sponsorship

Sponsorship is planned, not yet open. Funds would go to SynerGro AI Corp.

## Files (sha256)

```
e33166b9793c9f8d1dec183f194afa0ffeb449edf4c80adb32c9bf879d967ff0  roman_wheel_node-1.2.0-py3-none-any.whl
11a2c54bbd9e362ad2331304f8729e55d2a6452bec7b10b577ccaf0048eb0a08  roman_wheel_node-1.2.0.tar.gz
```
