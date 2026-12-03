"""Regenerate the PR body for SynerGro-AI/roman-wheel-node#4 from results/phase4 (aggregates only)."""
import json, os, subprocess
R = "/workspace/rwn-release/roman-wheel-node/results/phase4"
spent = round(sum(json.loads(l)["usd"] for l in open("/workspace/rwn-release/roman-wheel-node/phase3/cache/spend.jsonl") if l.strip()), 2)
summary = open(os.path.join(R, "SUMMARY.md")).read().split("\n", 2)[2]
panel = os.path.exists(os.path.join(R, "fresh_panel.json"))
body = f"""Phase 4 deploys the Roman Wheel Node in **shadow mode**: a frozen policy watches an agent's claims and logs every decision without changing the agent's output. A fresh-data pipeline (log, label, certify) can then earn a 1–2% certificate on claims the node was never tuned on. This PR is stacked on #3 (`phase3-scifact`). **Draft. Do not merge, tag or publish.**

## What's built
- **Frozen policy:** `src/roman_wheel_node/policies/rwn-policy-4.0.0.json`, loaded by `roman_wheel_node.policy.load_policy()`.
  - The loader pins the policy's sha256 and refuses an edited or swapped file.
  - Outcomes are **ACCEPT / NOT_SURE / BLOCK** only, and the policy is accept-only.
  - Anything uncertain or erroring becomes NOT_SURE. An exact-copy gate failure is BLOCK.
  - Profiles:
    - `local` (default, free): DeBERTa-v3-base NLI + overlap.
    - `local-lite`: ONNX nli + overlap.
    - `panel`: the Phase 3e certified configuration, paid and opt-in. It reproduces 3e exactly: 63 accepted / 1 false on SciFact dev, and 36 / 0 on Climate-FEVER.
- **Shadow runtime:** `ShadowRunner` in `shadow.py`, plus the CLI `python -m roman_wheel_node.shadow`.
  - Decisions go through a hash-chained `ClaimTrace`, and claims are logged to `fresh_claims.jsonl`.
  - The wrapped agent returns the same object, and its exceptions propagate unchanged.
  - Enforce mode is opt-in.
- **Sources:** `sources.py`, with the exact-copy gate, BM25 retrieval, and local NLI on CPU or CUDA.
  - **xAI judges are OFF by default.** `XAIPanel` needs `enable=True` and a `cap_usd`, and the key isn't read before then.
- **Fresh pipeline:** `python -m roman_wheel_node.fresh prereg | label | import-labels | certify`.
  - It tests one pre-registered fixed rule with one-sided Clopper-Pearson (δ = 0.05), with no search.
  - **299 / 149 / 59 error-free accepts certify 1% / 2% / 5%.**
- **Runbook:** `PHASE4_DESKTOP.md`, covering Windows + GPU, the Seraphina hook (SynerGro-AI/Seraphina.AGIv1.0.8#5), and where the logs go.
- **Tests:** `tests/test_phase4_shadow.py` adds 13 tests (property tests: shadow never alters outputs, everything fails closed, judges off by default, the key is never read). **188 passed, 2 skipped.**
- **Docs:** README Phase 4 section, SAFETY.md G5–G8 + §b8, CHANGELOG.

## Fresh-set results (run on the box)
{summary}
- **Free local sources are much weaker than the judge panel.** COVID-Fact's one-word counterfactual claims fool small NLI models.
- {"The paid panel run is in the table above." if panel else "The paid panel run on the fresh sets is still in progress. Its results will be added here when it finishes."}
- xAI spend so far: ${spent} of the $320 cap (the runner stops at $315). The shipped shadow defaults make no paid calls.
- **Honesty:** the only certificate behind any profile is Phase 3e's: false accepts ≤ 5% of accepts, on SciFact, with the panel profile. **Nothing is certified at 1% or 2%.** HealthVer and COVID-Fact are internal and unlicensed, so only aggregates are committed.

## Finding
The int8 ONNX DeBERTa-v3-small NLI gives different outputs for the same input on the box's CPU (onnxruntime 1.31). The default `local` profile leaves it out. The audit log records the scores actually used, so replay stays exact.
"""
open("/tmp/p4_pr_full.md", "w").write(body)
print(subprocess.run(["gh", "pr", "edit", "4", "--repo", "SynerGro-AI/roman-wheel-node", "--body-file", "/tmp/p4_pr_full.md"], capture_output=True, text=True).stdout)
