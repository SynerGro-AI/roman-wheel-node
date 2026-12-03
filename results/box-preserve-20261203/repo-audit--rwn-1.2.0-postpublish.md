# roman-wheel-node 1.2.0: post-publish audit

Audited Sat Oct 24, 2026 (MT, America/Edmonton). Everything was done in /tmp with fresh clones, uv venvs and caches; /tmp was wiped afterwards. Nothing was pushed, commented on, yanked or uploaded, and nobody was contacted.

## Verdict

**Do not yank. Ship 1.2.1.** The two files on PyPI are intact and byte-identical to git `9dcdb4f`. The wheel rebuilds reproducibly. Installed from the wheel, the package passes the repo tests on 3.9, 3.10 and 3.14 (also under `-W error`). The fitter is deterministic and really fits from data. The policy 4.3.0 file says what the README says: local profiles only, no hosted-model output, not certified.

1.2.1 is still needed for these reasons:
- the release was a manual upload without provenance;
- a confirmed Windows crash or fail-closed path on non-ASCII claims;
- fit CLI validation crashes;
- one silent `except`;
- three README statements that are false or need qualifying.

None of these makes 1.2.0 unsafe: every failure path fails closed to NOT_SURE or BLOCK, or it raises.

## 1. Hashes, provenance, contents

| check | result |
|---|---|
| wheel sha256 `e33166b9…67ff0` | match (PyPI upload 17:33:53Z = 11:33 AM MT) |
| sdist sha256 `11a2c54b…a0b08` | match (17:33:54Z = 11:33 AM MT) |
| releases on PyPI | 1.2.0 only, not yanked |
| sdist/wheel vs `git archive 9dcdb4f` | every shipped file byte-identical; the sdist adds only PKG-INFO, setup.cfg and egg-info; repo-only dirs (research phases, results, workflows, benchmarks/train_sim.py) correctly excluded; no secrets |
| local rebuild (setuptools 84.2.1, build 1.6.1) | identical wheel tree, including METADATA and RECORD |
| `twine check --strict` | pass, both files |

**PROCESS FINDING (high): 1.2.0 was not published the way RELEASING.md says.**
- The `v1.2.0` tag does not exist; the remote has only `v1.0.0`.
- PyPI's integrity API returns 404 for both files, so there is no attestation or provenance.
- The upload (11:33 AM MT) came **22 minutes before** PR #7 merged as `9dcdb4f` (11:55:55 AM MT). It matches the PR-branch commit `13725f7` (11:26:48 AM MT), which has the same tree.
- So the release was uploaded by hand from the PR branch, not by `.github/workflows/release.yml`. RELEASING.md says "Releases are published to PyPI only by `.github/workflows/release.yml`".
- The contents are correct (identical tree), so this is a provenance and process gap, not a tampering finding.
- Fix: tag `v1.2.1` on main and publish only through release.yml (trusted publishing plus the `pypi` environment reviewer), so the files carry attestations.
- Also note that the CI badge and CI runs are affected by the org billing lock.

## 2. Installed-wheel tests (repo copy with `src/` removed)

| Python | result |
|---|---|
| 3.9.25 | 246 passed, 4 skipped |
| 3.10.22 | 246 passed, 4 skipped |
| 3.14.9 | 246 passed, 4 skipped; also with `-W error` |
| 3.10, unpacked sdist, `-W error` | 206 passed, 14 skipped (matches README) |
| 3.10, `RWN_FULL_BENCH=1 tests/test_bench.py -W error` | 23 passed (4 min 03 s) |
| 3.14, `PYTHONWARNDEFAULTENCODING=1 -W error::EncodingWarning` | **126 failed**, 120 passed (see bug B1) |

Skips on a fresh clone:
- `test_bench.py:116` and `:176` need RWN_FULL_BENCH.
- `test_fit.py:171` needs `phase3/cache/step2`, which is not in git.
- `test_phase5_pairs.py:70` needs the internal COVID-Fact cache.

## 3. Fit: determinism, real fitting, policy 4.3.0

I used real data: 809 SciFact train claims (325 SUPPORT, 315 NEI, 169 CONTRADICT), downloaded from the official SciFact release. Profile `overlap`, `--alphas 0.2,0.1`.
- **Deterministic:** two separate 3.10 processes and one 3.14 process gave byte-identical output (sha `c1267445…56d8`). `time.time()` goes only into temporary ledgers, never into the policy.
- **Real fitting:**
  - One-byte claim edit at row 21 (a block-maximum SUPPORT row) changed the output.
  - One label flip changed it.
  - An edit to row 0 or to an id did not change it. That is expected: isotonic blocks depend only on block maxima, and ids are unused.
  - The fit produced data-derived calibrators (13 PAV blocks), reliability 0.6609 and out-of-fold 172 accepts / 62 false. It was not certified, so it reports "No profile is certified at any level." No `random`, no mocks.
- **Policy 4.3.0 claim ("local profiles only, no xAI-fitted weights, no certificate"): holds for the shipped file.**
  - Profiles: `local` (nli2+overlap) and `local-lite` (nli+overlap) only. `certified.alpha` is null for both.
  - `data_licences`: SciFact train only, no hosted-model output. No xai/grok strings in the package.
  - n=799, 5 folds, cutoffs 0.413 / 0.457.
  - The body hash `6f60f07b…38a2` matches the pin at policy.py:54, and `load_policy()` verifies it. The raw file sha is 3238a6f4…; the pin is over the canonical body, as documented.
  - SciFact licences confirmed from its LICENSE.md: claims CC BY 4.0, abstracts ODC-By 1.0.
  - **Limitation:** the shipped weights cannot be independently reproduced from public data. `phase6/refit_policy_43.py` and `test_fit.py:171` need the private feature cache `phase3/cache/step2`. My public-data overlap calibrator shares several knots with the shipped one (0.32, 0.4206, 0.8214, 0.8857, 0.95), which is consistent with SciFact provenance, but the pools differ (809 vs 799). The README's dev numbers (58/300 with 6 FA; 16 with 1 FA) match the committed `results/phase6/refit_43.txt`, but I did not recompute them (that needs the models and the cache).

### Fit bugs
- **F1** `--folds 1` crashes with IndexError at `fit.py:183` (`vs[-1]` on an empty calibrator). The cause is the empty fold-training set built at `fit.py:237`.
- **F2** `--folds 0` and `--folds -1` are not validated and end with a misleading "no out-of-fold accept" error. Fix: require `folds >= 2` in `fit_profile` and in the CLI.
- **F3** `fit.py:312-313`: the error says "both classes in every fold", but the check only counts totals (`sum(ys) < folds`). Putting all 5 positives in one fold gets past it. Either enforce it per fold or reword the message.
- **F4** `fit.py:517`: `rows = load_examples(args.examples)` is outside the try, so a bad label or bad JSONL shows a raw traceback instead of `ap.error`.
- NaN and inf scores are correctly rejected.

## 4. Other bugs (package)

- **B1 (medium, CONFIRMED on real Windows CPython 3.12.10 embeddable under Wine, cp1252): non-ASCII claims break the trace on Windows.**
  - `trace.py:346` opens the log with `open(path, "a")` and no encoding, then writes `_canon(rec).decode()`. `_canon` uses `ensure_ascii=False`.
  - `ClaimTrace.submit("IL-6 ≥ 2 pg/mL in α-cells")` raised `UnicodeEncodeError` at trace.py:347. Through `ShadowRunner.observe` it becomes NOT_SURE `error:UnicodeEncodeError`; the claim is lost, though it fails closed.
  - `"café"` is written as cp1252 byte 0xE9. Replaying that log on Linux raises `UnicodeDecodeError`, so logs are not portable across OSes.
  - The same pattern (no `encoding="utf-8"`) appears at:
    - trace.py:415
    - core.py:107 and :114
    - shadow.py:306, :345 and :353 (the CLI reads UTF-8 corpus and claims files in the locale encoding)
    - fresh.py:144, :219 and :299
    - dependence.py:155 and :164
    - sources.py:177
  - Fix: add `encoding="utf-8"` everywhere, and add a CI test run with `PYTHONWARNDEFAULTENCODING=1 -W error::EncodingWarning` plus a Windows job.
- **B2 (low): silent except at `shadow.py:308-309`** (`except Exception: pass` in `_error`). If errors.jsonl cannot be written, the error disappears. This breaks the "no silent paths" rule. Fall back to `sys.stderr`, or re-raise.
- **B3 (low): source load failures are only stored, never surfaced.** `sources.py:118` and `:133` put the failure in `self.errors`. With torch/transformers missing, every claim is NOT_SURE with reason `error:KeyError` (shadow.py:112-115). The missing source is not named in the reason, and the only place it shows is `available_sources` in the summary. Fix: name the missing source in the reason and warn once when it loads.
- Broad excepts at shadow.py 112, 208, 226, 257 and 268 are intentional fail-closed paths, and their reasons are recorded. That's OK.

## 5. README / long-description claims

| claim | status |
|---|---|
| Python 3.9+, stdlib only, zero dependencies | verified (`Requires-Dist` empty; extras optional) |
| n_min 299/149/59 for 1/2/5% | verified (ceil(log .05 / log(1-α))) |
| LiveWeights half-life 150, ThresholdLearner 500 | verified in code |
| Policy 4.3.0 not certified at any level; local only | verified (file) |
| Dev results 58/300, 6 FA, 89.7%; local-lite 16/1, 93.8% (README:12-13, 353-354) | matches the committed results/phase6/refit_43.txt; **not reproducible from public repo** (private cache) |
| "the package makes no API calls" (README:11; also :329, :369) | **needs a qualifier:** `nli2` given as a Hugging Face hub id calls `from_pretrained` (sources.py:126-128), which downloads from the Hub, and the Hub client may send its own telemetry unless `HF_HUB_OFFLINE` / `HF_HUB_DISABLE_TELEMETRY` is set. There are no LLM API calls and no network at import. |
| README:423 "In the repository 248 pass and 2 … skip … (then all 250 pass)" | **false on a fresh clone:** 246 pass / 4 skip, and with RWN_FULL_BENCH=1, 248 / 2. Two tests depend on local caches that are not in git. |
| README:423 "passes under `pytest -W error`" | true; not true under EncodingWarning (B1) |
| sdist: 206 pass / 14 skip | verified |
| test_fit uses "deterministic synthetic data"; bench generator uses seeded `random.Random` (bench/generator.py:32, :327) | disclosed and labelled synthetic. Under the "no sims" rule, the bench is a labelled exception; real-data claims rest on SciFact only. Results tables (README 160-353) not recomputed. |

## 6. Scan: random, mocks, network, telemetry

- No `random` in the package outside `bench/` (seeded, labelled synthetic).
- No mocks in the package.
- No subprocess or eval.
- No network at import.
- No telemetry of its own. The only network path is the optional HF `from_pretrained` (see above).
- Credential redaction in shadow.py:304 is OK.

## 7. Licence and metadata

- `License-Expression: MIT`; LICENSE is included in both files.
- `requires_python >=3.9`; dependencies `[]`.
- The four project URLs resolve to the right repo.
- Missing:
  - per-version `Programming Language :: Python :: 3.x` classifiers;
  - a `Development Status` classifier;
  - `author_email` is empty.
- CI matrix is 3.9-3.13; 3.14 passes locally, so add it.

## Recommendation: no yank; release 1.2.1 through release.yml from tag v1.2.1

1. `encoding="utf-8"` on every `open` (B1), plus an EncodingWarning-as-error test and a Windows CI job.
2. Validate `folds >= 2`; fix the per-fold class check or its message; put `load_examples` inside the CLI try (F1-F4).
3. Replace `shadow.py:308` `pass` with a stderr fallback (B2); name missing sources in reasons (B3).
4. README:423 test counts → "246 pass / 4 skip on a fresh clone (2 need local caches, 2 need RWN_FULL_BENCH)". Qualify "no API calls" (HF Hub download when nli2 is a hub id). Label the dev numbers as not reproducible without the feature cache, or publish the features (SciFact licence allows it with attribution).
5. Add the classifiers and 3.14 to CI.
6. Publish only through the tagged workflow so PyPI has attestations. Optionally add a note to the 1.2.0 release notes that it was a manual upload from `13725f7`, whose tree is identical to `9dcdb4f`.

## Re-verify 1.2.1 (c9b1763)

Completed 2026-10-24 13:26 MDT (Grok Bot). Draft PR #8, `fix/1.2.1` head `c9b17631`, base `9dcdb4f`. Fresh clone in /tmp; nothing pushed, commented, merged, tagged or uploaded. Evidence: `/workspace/repo-audit/rwn-121-reverify-evidence/`.

**Verdict: NOT READY.** There is one new regression (R1), and the clean-checkout gate only reaches exit 0 with `RWN_FULL_BENCH=1` plus two `--deselect`s. Everything else checks out.

### Bugs
- **R1 (new, from the B1 fix), shadow.py:149-153 `_read_text_lines` → `data.splitlines()`, used at :407 for `claims == "-"`.** `str.splitlines` also splits on U+2028, U+2029 and U+0085. JSON with `ensure_ascii=False` carries these raw inside strings, so a stdin claim containing one crashes with an uncaught `JSONDecodeError` traceback (rc 1). This affects Linux and Windows alike. 9dcdb4f handled the same input; file input is fine. Proof: `test_stdin_unicode_separators.py` in the evidence folder fails at c9b1763 and passes after the fix `return data.split("\n")`.
- Low, pre-existing:
  - Invalid UTF-8 on stdin (or in a claims file) gives an uncaught `UnicodeDecodeError` traceback in the shadow CLI.
  - A malformed claims JSON line also tracebacks (shadow.py:407/410).
  - Deeply nested JSON in fit `--examples` raises an uncaught `RecursionError` (fit.py:129 catches only `ValueError`).
  - fit.py:321: the count-only error still says "with both classes in every fold".
  - A source that returns a malformed score (for example a float instead of `{"S":..}`) is reported as `error:missing_source:<src>` (shadow.py:145, `_missing_sources`). The reason text is misleading, but the decision is still fail-closed.
  - CHANGELOG.md:37 still says "1.2.0 (unreleased)" although 1.2.0 is on PyPI.

### Task 1: gate script
The regex is fragile, so I replaced it with an AST check.
- Adversarial set (rx/rxcases.py, 44 cases):
  - The original regex got 18 wrong. Seraphina's nested-call regex got 16 wrong.
  - Seraphina's false positives: 3+ nesting levels, parentheses inside strings, `**{"encoding":..}`, `open(` inside a string or comment, and a positional encoding argument.
  - Seraphina's false negatives: an `"rb" if b else "r"` ternary, `Path.open`, `io.open`, `codecs.open`, `builtins.open`, `read_text`/`write_text`, and `encoding=None`.
  - Any line regex also misses a multi-line call whose `encoding=` is removed on a continuation line.
- New `gatelib.text_io_violations` / `ast_text_io_findings` (AST; it flags a call whose source span touches an added line):
  - 0 of 53 cases wrong, including the multi-line diff case.
  - `gate_py.py` now calls it instead of the regex.
  - Backups are `gate_py.py.bak` and `gatelib.py.bak`; `scripts/README.md` is updated (`.bak` kept).
  - Known conservative false positive: `zipfile.ZipFile(p).open(name)`.
- Whole tree at 9dcdb4f:
  - The regex finds 137 hits; the AST check finds 193 (186 text I/O plus 7 subprocess `text=True`). All 137 are a subset, so there are no false negatives. The extra 56 are `read_text`/`write_text`/subprocess.
  - The original regex found 140. It missed bench/__main__.py:51,53 and had 5 false positives.
- AST gate results:
  - 9dcdb4f `--base 9dcdb4f~1`: 185 text-I/O findings, encoding run 128 failed, FAIL (as expected).
  - c9b1763: whole tree 0, diff 0.

### Task 2: gate rerun and revert proofs
- AST `gate_py.py` on c9b1763 `--base 9dcdb4f` gives FAIL in both configurations:
  - Clean (no env, no deselect): 266 passed, 4 skipped, diff findings 0, ruff ok, FAIL on the 4 skips: test_bench.py:116/177 (`RWN_FULL_BENCH`), test_fit.py:182 and test_phase5_pairs.py:70.
  - With `RWN_FULL_BENCH=1`: 268 passed, 2 skipped, FAIL on the 2 cache skips.
  - Seraphina's "268 passed, exit 0" holds only with `--deselect` of those two tests.
- Revert proofs re-run at head:
  - B3 ×3 and F1-F3 PASS through `revert_proof_all.py`.
  - The whole-commit reverse-apply of b427193 (46 files) and 107d194 conflicts at head, so B1 and B2 were proven at head by targeted mutation instead:
    - Dropping `encoding=` at trace.py:346/415 makes both test_encoding tests fail.
    - Replacing the shadow.py:361-365 stderr fallback with `pass` makes `test_unwritable_error_log_is_reported_on_stderr` fail.
  - Seraphina's 13/13 proofs at the fix commits stand.

### Task 3: deselected tests
- Neither deselect is in the repo; Seraphina passed them through `--pytest-args`. Both tests self-skip:
  - test_fit.py:181-182: `pytest.skip` when `phase3/cache/step2/local.json` is missing.
  - test_phase5_pairs.py:70: `skipif` when `phase3/cache/phase4/items.json` is missing. This cache is COVID-Fact, not SciFact; licence not verified.
- SciFact itself pins cleanly: `data.tar.gz` sha256 `11c62128…6d76be` (3,115,079 B, in `scifact.sha256`).
- The test still can't be reproduced from a fetch:
  - `s2_data.py` also needs the HealthVer raw CSVs, which are unlicensed and internal-only.
  - `s2_features.py` needs torch plus two Hugging Face models with no pinned revision.
  - The `nli_*` features are unrounded int8-ONNX floats compared for exact equality.
- I didn't run the tests here; that would need GBs of models and isn't bit-reproducible.
- Recommendation:
  - Publish a SciFact-only `step2` bundle (items subset plus `local.json` scores, CC BY 4.0 with attribution) as a sha256-pinned release asset.
  - Add `scripts/fetch_test_data.py` to fetch and verify it.
  - Change both tests to `pytest.fail("missing <path>; run: python scripts/fetch_test_data.py")` instead of skipping, and fetch in CI. COVID-Fact needs the same, or the test should be moved out of the default suite with a documented command.

### Task 4: B1-B3 and F1-F4 repros (repro.py)
- 9dcdb4f: 28 BUG (UTF-8), 34 BUG (`LANG=C` + `PYTHONIOENCODING=cp1252`), and 30 BUG under Wine with Windows CPython 3.12.10 (cp1252), where B1 is confirmed (trace `UnicodeEncodeError`, observe → `error:UnicodeEncodeError`).
- c9b1763, under UTF-8, C/cp1252 and Wine-Windows alike: only R1 and the pre-existing RecursionError remain. All of these pass:
  - B1 trace/replay with emoji and CJK, observe, the CLI from file and stdin, and `load_examples`.
  - B2 stderr fallback, broken stderr and ASCII stderr.
  - B3 missing nli2, missing nli_dir and nothing configured.
  - F1/F2 folds 1, 0, -1, 2.0, True, None, '3', 'abc'.
  - F3 per-fold checks.
  - F4: bad JSON or label, BOM, cp1252 bytes, NaN, missing file or directory, unwritable or directory output.

### Task 5: old tests using random/fake/mock (1.2.2 list)
Real violations (simulated data or fake sources), 15 sites in 7 files:
- test_core_band.py:9-12
- test_dependence.py:51-54, 80-84, 223-227, 241-251
- test_phase3e_rules.py:96-99, 112-116
- test_roman_wheel.py:54-66, 133-135, 246-248, 257-259, 269-272
- test_trace.py:281-286 (simulated good/liar sources)
- test_phase4_shadow.py:37-38 `fake_sources` constant scorer, used at :42, :148, :188, :225
- test_phase5_pairs.py:20-26 synthetic `_toy` items

Silent disappearance (worse than a skip):
- `if HAVE_HYP:` drops the hypothesis tests without any report when hypothesis is absent: test_trace.py:16/409, test_fail_closed.py:11/54, test_phase4_shadow.py:25/92. Use `pytest.importorskip` → fail instead.

Other skips:
- test_bench.py:103/116/164/177.

Legitimate:
- test_phase3_scaffold.py:43 (`delenv XAI_API_KEY`)
- test_phase4_shadow.py:220-224 (environ spy proving no key is read)
- test_trace.py:364-369 (forged attacker record)
- Seeded invariant fuzz at test_fail_closed.py:74-87 and test_trace.py:232-236, 441-454 (adversarial inputs, not simulated data). These are a grey area; the user decides.

### Task 6: docs, metadata and release
- Accurate:
  - README:430 counts are reproduced: 270 total; clean run 266 pass + 4 skip; 268 with `RWN_FULL_BENCH=1`; unpacked sdist against the wheel 226 pass + 14 skip.
  - `_version.py` is 1.2.1 and is the single source; the pyproject classifiers cover 3.9-3.14 plus Beta.
  - The CHANGELOG 1.2.1 entries match the code, apart from the R1 caveat on "reads stdin as UTF-8".
  - RELEASING matches release.yml.
- release.yml:
  - Publishes only from `v*` tags (`workflow_dispatch` runs build only).
  - The tag must equal `v{__version__}`, so only `v1.2.1` can publish 1.2.1.
  - The tag must be an ancestor of `origin/main`.
  - It uses trusted publishing (OIDC, no token) through the `pypi` environment, with a check that a required reviewer is set.
  - `pypa/gh-action-pypi-publish` v1.14.3 is pinned by SHA; attestations are on by default (not set explicitly).
  - actionlint reports 0 findings.
- Minor:
  - The release build doesn't run `ruff format --check` or the EncodingWarning run (ci.yml does).
  - Its `pytest -rs` reports but tolerates the 4 skips.

### Needed before merge
- Fix R1 (one line) and add the stdin U+2028 test.
- Decide on the two cache tests: make them fail loudly with a fetch script, or have the user approve them explicitly as documented opt-outs.
- The rest is 1.2.2.

## Re-verify 1.2.1 (0ee8243)

Auditor re-verify, 2026-10-24 14:45 MDT (UTC-6). PR #8 `fix/1.2.1` head 0ee8243, base 9dcdb4f. I made a fresh clone and venv under `/workspace/rv-rwn121`, with HOME and XDG_CACHE_HOME pointed at empty dirs (deleted afterwards). Nothing was pushed or commented, and `/workspace/rwn-release/wt-1.2.1` was not touched. Evidence: `/workspace/repo-audit/rwn-121-0ee8243-evidence/`.

**Verdict: NOT READY.** The R1–R8 fixes work and are all proven. But one new fail-closed regression and two stdin tracebacks remain, and the latter contradict the CHANGELOG claim. Two small doc gaps remain too.

### Reproduced
- **Gate.** I ran `gate_py.py <clone> 0ee8243 --base 9dcdb4f --workdir … --setup "python scripts/fetch_test_data.py"` with an empty HOME. It gives **PASS, 0 findings**: pytest -W error 283 passed, the EncodingWarning run 283 passed, and ruff is clean (`gate.out`). With an empty cache and no fetch, I get 1 failed (it fails loudly and prints the fetch command), 282 passed and 0 skipped.
- **Revert proofs.** I ran `revert_proof_all.py` with her `proofs2.spec`, copied with sha256s to `proofs-input/`. Result: **14/14 PROVEN**, logs in `proofs/`. Hand-checked proofs:
  - **R1:** the split on U+2028 gives a JSONDecodeError and rc 2. Right reason.
  - **R2-stdin:** a UnicodeDecodeError traceback gives rc 1 instead of 2. Right reason.
  - **R6b-no-skip:** a skip gives rc 0 instead of 1. Right reason.
  - **R6b-pins:** a tampered items.json isn't reported. Right reason.
  - **R7:** the checker flags all 3 guarded imports. Right reason.
  - **R6b-refit** fails only with a TypeError from the old signature, which is a weak proof. I checked by hand that the comparison is real: dropping 40 rows makes `build_doc(pool) != shipped`.
- **Data.**
  - The tarball sha and size match the pin.
  - A script confirms the features file has no text (1,099 rows of ids and scores) and its sha matches FEATURES_SHA256.
  - The fetch writes items.json 9b62c7ec… and local.json bb7f2af4…, which match the pins.
  - The live licences (CC BY 4.0 / ODC-By) and the attribution in DATA_LICENSES.md check out. **(b) OK**: the file can stay.
- **Skip paths.** The only skips left are `test_bench.py:103,153` (skipif when committed results are absent) and the module-level skips in test_no_dataset_text, test_phase3_scaffold, test_phase3e_rules, test_phase5_pairs and test_quote_gates_research (repo-only folders). None of them fire in a checkout: 0 skipped there. No HAVE_HYP or importorskip is left. The test_test_deps AST check misses `importlib.import_module("hypothesis")` inside try (low, 1.2.2).
- **Workflows.** actionlint 1.7.12 is clean. release.yml triggers on `push: tags: v*`, plus `workflow_dispatch`, which only builds because publish has `if: startsWith(github.ref,'refs/tags/v')`. It also:
  - checks that the tag is on main and that the tag equals the version;
  - runs ruff check plus format --check, the fetch step, and pytest -W error -rs piped through tee with pipefail, then **fails on any `^SKIPPED`** (I simulated this);
  - runs the EncodingWarning run, the build, twine --strict and a fresh-venv wheel smoke test;
  - requires a reviewer on the pypi environment.
- **(a) COVID-Fact.** `phase5/check_manifest_from_data.py` exits 0 with "manifest reproduces from data", 1 with "manifest sha256 does not reproduce / FAILED" (tested with a copy missing one item), and 2 when the cache is missing (tested read-only against the maintainer cache). **But README.md:433 only names the script.** It does not give the command or the expected output, so the condition is not met.
- **(c) sdist per Python.** I unpacked the sdist and ran it against the installed wheel (import resolved from site-packages) with `pytest -W error -rs` in uv venvs:

| Python | passed | skipped | failed |
|---|---|---|---|
| 3.9.25 | 238 | 11 | 0 |
| 3.10.22 | 238 | 11 | 0 |
| 3.11.17 | 238 | 11 | 0 |
| 3.12.15 | 238 | 11 | 0 |
| 3.13.17 | 238 | 11 | 0 |
| 3.14.9 | 238 | 11 | 0 |

  Each of the 11 skips is labelled: 5 module-level skips for repo-only phase3/phase5/results, and 3+3 parametrised `test_bench` cases for committed results that aren't shipped. They are justified and match README.md:433.

### Adversarial (74 cases, `adversarial.py` / `adversarial-results.json`: 63 OK, 11 BUG)
These all behave correctly: LF/CRLF with 9 separator claims; BOM, binary, UTF-16 and NUL input give exit 2; empty stdin gives rc 0; deep nesting at max+1 and at 200k depth is clean; the R4a wording and the R4b labels are right.

### Fix list
Blocking for 1.2.1:
1. **`src/roman_wheel_node/shadow.py:161`.** `_malformed_scores.ok()` doesn't catch OverflowError. As a result, `{"S": 10**400}` raises out of the `except` handler in `FrozenNode.decide` (`shadow.py:112`, called at :116) instead of returning NOT_SURE. **This is a regression**: at 9dcdb4f and c9b1763 it gave `error:OverflowError`. Fix: catch OverflowError (or Exception) in ok(), and add a test.
2. **`shadow.py:170-171` (`_read_text_lines`).** With stdin closed (`sys.stdin is None`) you get an AttributeError traceback. Fix: treat None as empty, or call `ap.error("stdin is closed")`.
3. **`shadow.py:177-184` (`_write_line`, called at :485).** A lone surrogate `"\ud800"` in valid JSON on stdin gives a UnicodeEncodeError traceback, which contradicts CHANGELOG.md:26-28. Fix: encode with `errors="surrogatepass"`/`"backslashreplace"`, or emit with ensure_ascii, or reject it with exit 2.
4. **README.md:433.** Add the exact command `python phase5/check_manifest_from_data.py` and its expected output (`manifest reproduces from data`, exit 0; 1 on mismatch; 2 on missing cache). Sign-off (a) requires this.

1.2.2 (pre-existing, low):
5. `shadow.py:465` / `sources.py:30`: `--trust-given-evidence` with non-list or non-str evidence gives a traceback.
6. `sources.py:70`: non-str corpus sentences give a traceback.
7. `policy.py:227` (from `shadow.py:466`): a missing, binary or deep `--policy-file` gives a PolicyError or RecursionError traceback, not exit 2.
8. CR-only line endings: stdin gives rc 2 but a file gives rc 0.
9. `tests/test_test_deps.py:27`: also catch `importlib.import_module`/`__import__` inside try.

### Gate tooling (her proposals)
- **Implemented:** `--workdir DIR` (else `$GATE_WORKDIR`, else /tmp) in gatelib, gate_py, revert_proof and revert_proof_all (pass-through), and `--setup CMD` (repeatable) in gate_py. Setup runs in the clone with the venv first on PATH, is recorded as a step, and a failure fails the gate.
  - Backups: `*.bak2` and `revert_proof_all.py.bak3`, plus `README.md.bak3`.
  - Self-tests: **17/17 passed**. The 10 revert_proof tests are unchanged, and 7 new ones are in `tests/test_gate_tools.py`: resolution order, clone location, a loud failure without setup, setup in the clone with the venv python, a failing setup failing the gate, env workdir, and revert_proof --workdir PROVEN with cleanup.
- **Rejected:** `git diff -w`. Python indentation is semantic, so it could hide a dedented skip or except.
- **Deferred:** prose/'mocks' tokenising. It is not small and not clearly right.
- **Kept:** "new module = BUILD_ERROR". The `patch:` route is the correct way to handle it.

## Re-verify 1.2.1 (0f37aac)

Auditor re-verify, 2026-10-24 15:15 MDT (UTC-6). PR #8 `fix/1.2.1` head 0f37aac (0ee8243..0f37aac: ac7e9fe, 68e1826, 31cbfb0, c3682ff, 0f37aac), base 9dcdb4f. Fresh clone and venv under `/workspace/rv-0f37aac` (HOME/XDG_CACHE_HOME pointed at empty dirs there); `/workspace/rwn-release/wt-1.2.1` and every other worktree untouched; nothing pushed, commented, merged, tagged or published. Evidence: `/workspace/repo-audit/rwn-121-0f37aac-evidence/` (`SHA256SUMS`).

**Verdict: NOT READY — two small doc-only fixes (no code change needed).** All five fixes work, are proven by real assertion failures, and the gate and sdist matrix are exactly as claimed. What blocks is one CHANGELOG claim that the code contradicts and one pre-existing crash missing from the new known-issues list.

### Reproduced
- **Gate** (`gate.out`): `gate_py.py <clone> 0f37aac --base 9dcdb4f --setup "python scripts/fetch_test_data.py" --workdir …`: **PASS, 0 findings**. pytest -W error -rs 290 passed, 0 skipped, 0 warnings; EncodingWarning run 290 passed; ruff check clean and `ruff format --check` 107 files clean (`ruff.out`, ruff 0.17.2). Fetch pins items.json 9b62c7ec…, local.json bb7f2af4….
- **Revert proofs** (`proofs-summary.out`, `proofs/`, inputs + sha256 in `proofs-input/`): **21/21 PROVEN**, 0 NOT_PROVEN / BUILD_ERROR. Every failure is an `AssertionError` in the test body, not a build break:
  - R2 (patch r2-old-inline-loading.diff, which restores ebd9320^ shadow.py loading byte-for-byte): rc 1 UnicodeDecodeError / FileNotFoundError traceback vs expected rc 2.
  - R4b (patch r4b-old-missing-label.diff, restores the 86bfb63^ label line and old `_missing_sources`; leaves `_malformed_scores` defined but unused, harmless): `error:missing_source:nli2` != `error:malformed_score:nli2`.
  - R9: `error:OverflowError` != `error:malformed_score:nli2`. R10: `AttributeError: 'NoneType' … read`, rc 1 vs 2. R11 stdin/claims: `UnicodeEncodeError … surrogates not allowed`, rc 1 vs 2. R11 corpus: message mismatch (see 1.2.2 item 3). R12-readme: command string absent; R12-bad-cache: bad-utf8 rc 1 vs 2.
- **R9 bisect** (`bisect_overflow.py/.out`, S=10**400 through `decide` at each commit's tree): 9dcdb4f…9b1b785 fail safe (`error:OverflowError`), **86bfb63, c251052, 0ee8243 raise OverflowError** at a=1 and a=0, ac7e9fe and 0f37aac give NOT_SURE (a=1) / BLOCK (a=0) with `error:malformed_score:nli2`. 86bfb63 introduced it; ac7e9fe fixes it.
- **R12 / COVID-Fact** (`manifest-real.out`, `manifest-cases.out`): a real cache exists on the box (`/workspace/rwn-release/roman-wheel-node/phase3/cache/phase4/items.json`, 6,311 items of which 4,086 covidfact, sha256 in `manifest-cache.sha256`, unchanged after the run). Read-only `python phase5/check_manifest_from_data.py --items <it>` from the clone: **"manifest reproduces from data", rc 0**. Tampered copies: one item dropped → rc 1 + FAILED; one SUPPORT flipped to REFUTE → rc 1; missing key, truncated JSON, binary, 100k-deep nesting, dict, list of ints, empty file, a directory, a missing path → all rc 2 with a reason, no traceback. README.md:433 now gives the exact command, output and exit codes 0/1/2.
- **sdist**: `uv build` of 0f37aac contains no `tests/test_repo_*.py` (`sdist-tests.txt`); MANIFEST.in excludes all three.
- **sdist matrix** (`sdist-matrix.out`, `/workspace/scripts/rwn_sdist_matrix.sh` reviewed first): 3.9, 3.10, 3.11, 3.12, 3.13, 3.14 each **241 passed, 11 skipped**, exit 0. Independent strict re-run on 3.14 recording pytest's own rc (`sdist-py314-strict.out`): rc 0, 241/11, the 11 skips are the 5 repo-only module skips and 3+3 `test_bench` committed-results cases, matching README.md:433.
- **CHANGELOG** 0f37aac: "Known issues (planned for 1.2.2, target 2026-11-06)" lists 5 items (trust-given-evidence types, corpus non-text sentences, policy-file tracebacks, CR-only mismatch, test_test_deps import forms), matching the 0ee8243 low items. The R2 bullet now names lone surrogates and closed stdin.

### Adversarial (`adversarial.py` → `adversarial.out` / `adversarial-results.json`: 58 cases, 57 OK, 1 not fixable in the package; plus `adversarial-extra.out`)
- **R9**: ±10**400, `__float__` raising RuntimeError / OverflowError, returning str, infinite recursion, nan, ±inf, a 100,000-digit string, "1e999", "abc", 50-deep nested dicts, list, {}, None, complex, Decimal 1e400, Fraction 10**400, bytes, 2.0, a raising Mapping entry: all `observe` → NOT_SURE `error:malformed_score:nli2` with **errors == 0**, `decide` NOT_SURE at a=1 and BLOCK at a=0. 3,000 random S values × a∈{1,0}: never raises, a=0 always BLOCK.
- **R10**: `0<&-` → rc 2 "stdin is closed: …"; stdin opened write-only (EBADF) → rc 2 "cannot read stdin: Bad file descriptor"; fd 0 closed after start → same; `sys.stdin` closed → rc 2 "read of closed file"; /dev/null → rc 0. **Stdin redirected from a directory** → rc 1 `Fatal Python error: init_sys_streams: <stdin> is a directory` from CPython before any package code runs; not fixable in roman-wheel-node and not claimed by the CHANGELOG (noted, not a finding).
- **R11**: U+D800, DBFF, DC00, DFFF, DABC in the claim, a nested key and a 4-deep list, via stdin, `--claims` file and `--corpus` file: all rc 2 naming `line 2` and the code point. Reversed pair `\udc00\ud800` rejected. Pairs `\ud83d\ude00`, `\ud800\udc00`, `\udbff\udfff`, `\ud834\udd1e` round-trip exactly (stdin and file). Raw ED A0 80 bytes → "not UTF-8" rc 2. 400-claim fuzz (ASCII/astral/pairs/lone/U+2028): lone → rc 2, otherwise exact echo. A valid corpus row with a lone surrogate: 0ee8243 rc 1 traceback, 0f37aac rc 2.
- **CR-only (live)**: `a\rb\r` on stdin → rc 2 "stdin: line 1: not JSON (… Extra data …)"; the same bytes as a claims file → rc 0, 2 claims. Exactly as the known-issues entry says.
- **Diff review** (0ee8243..0f37aac, 8 files, +192/−7): no mocks, skips, xfails or importorskip added. `ok()`'s `except Exception` (shadow.py:162) is acceptable: it only turns an unconvertible score into "malformed" and therefore NOT_SURE/BLOCK. `_read_claims`' `except (OSError, ValueError)` (shadow.py:250) only maps read failures to a usage error. The closed-stdin test's `os.name == "nt"` branch (tests/test_shadow_cli_input.py:242-249) still asserts (rc 0 on DEVNULL); it is a platform branch, not a skip.

### Fix list
Blocking for 1.2.1 (doc only, no decision change):
1. **CHANGELOG.md:30-31** (and the docstring at src/roman_wheel_node/shadow.py:157) say a score "not a number in [0, 1]" gives `error:malformed_score`. In fact `float()` is applied by both `ok()` (shadow.py:161) and `Policy.calibrate` (policy.py:136), so S = `"0.5"`, `"1"` or `True` is accepted as a score and can ACCEPT (verified at 9dcdb4f and 0f37aac: `ACCEPT accept_margin`). This is pre-existing and not a regression, but the new release note states otherwise. Fix: reword to "an S that `float()` cannot turn into a finite value in [0, 1]" and add strict numeric typing (reject str/bool in `ok()` and `calibrate`) to the 1.2.2 list. Changing the code in 1.2.1 would change decisions.
2. **CHANGELOG.md:52-63** known issues: add the library-API case, where `FrozenNode.decide()` with a claim holding a lone surrogate raises `UnicodeEncodeError` while writing the log (pre-existing at 9dcdb4f and 0ee8243; `ShadowRunner.observe` fails closed to NOT_SURE `error:UnicodeEncodeError`; the CLI is covered by R11). The list's "never an ACCEPT" sentence stays true.

1.2.2 / low (non-blocking):
3. tests/test_shadow_cli_input.py:44 / :69-78: the corpus surrogate case reuses BAD_INPUTS, whose line 1 `{"claim": "a."}` is not a valid corpus row. Without the fix it fails on the message (rc 2, "line 1: needs 'doc_id'") instead of the real pre-fix traceback. Add a case with a valid corpus row holding `\ud800`.
4. src/roman_wheel_node/shadow.py:222 docstring says "the first unpaired surrogate", but the LIFO stack reports a later one (`{"claim":"\ud801","z":"\udfff"}` names `\udfff`). The line number is right; fix the word or the traversal order.

### Tooling and housekeeping
- `/workspace/scripts/rwn_sdist_matrix.sh` is safe (mktemp dir under GATE_WORKDIR, `trap rm -rf`, clone, uv build/venv, installs the wheel plus [test] from PyPI). But it ignores pytest's exit code and only greps the `tail -1` summary for "failed|error", so "no tests ran", an interrupted run or a crash with no summary would count as a pass. It also doesn't check expected counts. Suggest `set -o pipefail`, capturing `$?`, requiring `passed` and failing on "no tests ran", plus optional expected-count args. This run's per-Python lines all show real counts, and the strict 3.14 run confirms rc 0.
- `/tmp/revert-proof-m07ykyvl` (16M, clone of wt-1.2.1 at c1f7bef, clean tree, no .revert.patch) and `-venv` (36K, no pip; its `pyvenv.cfg` command has no `--system-site-packages`) were created 2026-10-24 14:18:30 MDT. Ensurepip was killed mid-way. Both are idle: no process has them as cwd or open fd at 15:12 MDT. But neither our current revert_proof.py nor its .bak2 snapshot made them (both pass `--system-site-packages`), and the old .bak writes .revert.patch first. So they are **not clearly ours: left in place**. Another agent's `/tmp/r4fix-*` was not touched.

## Delta (781848c)

Auditor delta check, 2026-10-24 15:58 MDT (UTC-6). `fix/1.2.1` head 781848c (6eaf473, 781848c on top of 0f37aac), fetched into my own clone `/workspace/rv-0f37aac`; no worktree touched, nothing pushed, commented, merged, tagged or published. Evidence: `/workspace/repo-audit/rwn-121-781848c-evidence/` (`SHA256SUMS`).

**Verdict: READY to merge PR #8 (no tag, no publish).**

- **Scope.** `git diff --stat 0f37aac..781848c`: CHANGELOG.md (+16/−4) and src/roman_wheel_node/shadow.py (+1/−1). shadow.py's AST is identical to 0f37aac once docstrings are blanked, so the change is docstring only, with no code. Her proof changes live outside the repo, in `/workspace/rwn-121-tools/`: `proofs2.spec` (R11 lines switched to `patch:`) and the new `patches/r11-no-surrogate-check.diff`. Copies with sha256 are in `proofs-input/`; r2 and r4b are unchanged (54dfc2a7…, fcfca0ef…).
- **Fix 1.** CHANGELOG.md:30-32 and the `_malformed_scores` docstring (shadow.py:157) now say "an S that `float()` cannot turn into a finite value in [0, 1]". This is accurate. Live at 781848c (`behaviour.out`), `"0.5"`, `"1"` and `True` → ACCEPT accept_margin, as before, and 10**400 → NOT_SURE `error:malformed_score:nli2`.
- **Fix 2 and the other three 1.2.2 additions.** CHANGELOG.md:65-75 adds 4 items: strict score typing; `FrozenNode.decide()` raising UnicodeEncodeError on a lone surrogate (reproduced live: it still raises); the corpus test needing a valid row; and the `_lone_surrogate` "first" docstring. Each one matches the 0f37aac findings and is worded accurately. The list now has 9 items, with target 2026-11-06.
- **Changed intro sentence** (CHANGELOG.md:54-55: "These are not fixed in 1.2.1. Apart from score typing, which is unchanged since 1.2.0, none changes a decision … never an ACCEPT"). **Accurate.** Score typing is the only item that can yield an ACCEPT (a str or bool S), and it is carved out explicitly. The rest are crashes, exit-code mismatches, or test and docstring gaps. Dropping "These predate 1.2.1" is also correct, because the corpus-test and docstring items were introduced in 1.2.1.
- **Gate** (`gate.out`): **PASS, 0 findings**. pytest -W error 290 passed, the EncodingWarning run 290 passed, ruff check is clean and format --check has 107 files clean (`ruff.out`).
- **Revert proofs** (`proofs-summary.out`, `proofs/`): **21/21 PROVEN**, with 0 conflict, NOT_PROVEN or BUILD_ERROR. I confirmed the REVERT_CONFLICT cause: 31cbfb0's CHANGELOG hunk no longer reverses (`patch failed: CHANGELOG.md:24`), while its shadow.py part reverses cleanly. `r11-no-surrogate-check.diff` applied to 781848c gives exactly the reverse of `diff 31cbfb0 31cbfb0^ -- shadow.py`: the `import re`, the 3-line check in `_jsonl_objects`, `_SURROGATE` and `_lone_surrogate` are removed, with nothing else changed. R11 stdin/claims fail with real AssertionErrors (UnicodeEncodeError traceback, rc 1 vs 2). R11 corpus fails on the message, as already listed in 1.2.2.
- **sdist spot check** with her updated `rwn_sdist_matrix.sh --expect 241 11 3.9 3.14` (`sdist-matrix.out`, `sdist-logs/`): 3.9 OK rc=0 241 passed, 11 skipped; 3.14 OK rc=0 241 passed, 11 skipped; exit 0.
- **Script review.** It now has `set -o pipefail`. It fails a Python on any of these: pytest rc ≠ 0, no summary line, 0 passed, failed/error/xfailed/xpassed/warning/"no tests ran" in the summary, or (with `--expect`) counts that differ. Usage, clone and build errors exit 2, and it keeps the logs. I found no false-pass path when `--expect` is given. Residual weaknesses, non-blocking:
  - (a) Without `--expect`, a run where test files are missing from the sdist still passes, so always pass `--expect`.
  - (b) It never checks that the venv's interpreter is the requested Python.
  - (c) The `[test]` dependencies install unpinned from PyPI.
- **Cleanup.** gatework, proofwork, sdwork, the bisect exports, the scratch HOME's uv cache and the fetched test data were all removed. `/workspace/rv-0f37aac` is now 50M (src plus venv). `/tmp/revert-proof-m07ykyvl` was left as reported before.
