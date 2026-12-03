## What

This PR adds the **Roman Wheel Node** as a claim gate in the `seraphina` package. The module is vendored from
[SynerGro-AI/roman-wheel-node](https://github.com/SynerGro-AI/roman-wheel-node) v1.0.0 (MIT, same license and copyright holder).

- `seraphina/roman_wheel_node.py`: an exact copy of upstream `src/roman_wheel_node/core.py` with an attribution header.
  The header records the upstream commit and the body's sha256, and a test verifies the hash, so the copy can't drift silently.
- `seraphina/claim_gate.py`:
  - `ClaimGate`: an exact-copy gate (`a`, or a SHA-256 match), then multi-source scoring.
    - Stateless by default: no files, deterministic.
    - With `ledger_dir=...` it learns source reliability and the ACCEPT cut-off from `feedback()`. The ledgers are append-only JSONL.
  - `gate_translation(original, translated, gate=None)`: gates an RWAST translation.
    - The exact-copy bit is the RWL1 carrier round-trip, `pack(unpack(pack(t))) == pack(t)`.
    - The sources are the three Triad axes (Geometric, Verification, Mercy-Civ).
    - An axis of exactly 0 vetoes, matching `TriadScore.consensus`.
    - The stateless default accepts at a geometric mean of 0.65 or more. The v1 floor of 0.35 would accept a one-line stub translation of an 8-line function, which scores 0.385.
- `seraphina/__init__.py` exports `ClaimGate`, `GateDecision` and `gate_translation`.
- `tests/test_claim_gate.py`: 11 tests, all passing locally (`python -m pytest -q tests`). Existing `glyph/tests`: 94 pass.

## Why vendored rather than a dependency
- The PyPI wheel stays dependency-free (`dependencies = []`).
- The wheel is reproducible: the exact bytes are pinned by sha256.
- `roman-wheel-node` is not on PyPI.

## Compatibility
- Purely additive. No existing function changes behaviour. `RomanWheelTriad`, `TriadScore` and the CLI are untouched.
- The wheel builds locally and includes both new modules.
- Note: this repo has no test CI workflow (only `publish.yml`, `sign-installer.yml` and CodeQL), so the tests were run locally.

## Proposed release (NOT part of this PR; do not merge/tag until approved)
**Proposed version: `1.2.0`.**
- A new public API calls for a minor bump.
- `1.1.0` would also work, but tag `v1.1.1` already exists (an unrelated Jan 2026 commit). Choosing 1.2.0 avoids a future patch-tag collision.
- PyPI currently has 1.0.8, 1.0.11 and 1.0.12.

Edits to make at release time:
1. `pyproject.toml`: `version = "1.2.0"`
2. `seraphina/__init__.py`: `__version__ = "1.2.0"`
3. `README.md`: add a "What's new in 1.2.0" section. The install example still says `→ seraphina 1.0.11`, and the hash table is for 1.0.11.
4. Add `release-notes-v1.2.0.md` (draft below).
5. Optional: `npm/package.json` is at `1.0.8` and `seraphina-agi` is **not on the npm registry** (404). Bump it only if npm publishing is actually planned.
6. Optional: `glyph-index.json` `latest` is still `1.0.9`. Update it only if a new `.glyph` artifact is built.

### Draft release notes: Seraphina.AGI 1.2.0, the Roman Wheel Node claim gate
1.2.0 adds a claim gate. Any claim, including an RWAST translation, can be required to pass an exact-copy check and
then a multi-source evidence check before it is trusted.

- `ClaimGate`: a SHA-256 / exact-copy gate, then a Bayesian combination of source scores.
  - Sources that are usually wrong are inverted automatically.
  - Any score of exactly 0 is a hard veto.
  - Stateless and deterministic by default. Optional learning from feedback uses append-only, replayable JSONL ledgers (`ledger_dir=`).
- `gate_translation()`: gates RWAST translations on RWL1 carrier integrity and the three Triad axes.
- Vendored `roman-wheel-node` 1.0.0, MIT, pinned by sha256. The engine still has zero dependencies.
- Benchmark of the upstream node: 92.1% correct calls on its baseline scenario, against a 92.5% Bayes-optimal ceiling
  (see the upstream README for all scenarios and known limits, including correlated sources).
- No changes to existing engine behaviour.

The OIDC pipeline is the same as before: pushing tag `v1.2.0` runs `.github/workflows/publish.yml`.
