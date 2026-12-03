#!/usr/bin/env bash
# NOT YET RUN. Requires explicit user approval. Does not publish to PyPI or npm, and does not tag Seraphina.
set -euo pipefail
cd /workspace/rwn-release/roman-wheel-node
gh repo create SynerGro-AI/roman-wheel-node --public \
  --description 'Roman Wheel Node: exact-copy gate + learning, append-only Bayesian source weighting for filtering agent claims. 92.1% on baseline vs 92.5% Bayes-optimal ceiling.' \
  --source . --remote origin --push
git tag -a v1.0.0 -m "Roman Wheel Node 1.0.0" && git push origin v1.0.0
gh release create v1.0.0 -R SynerGro-AI/roman-wheel-node --title "Roman Wheel Node 1.0.0" \
  --notes-file ../RELEASE_NOTES_roman-wheel-node_v1.0.0.md docs/suite_results.png
gh run list -R SynerGro-AI/roman-wheel-node -L 3
# Part B: branch + PR only (no merge, no tag)
cd ../Seraphina.AGIv1.0.8
git push -u origin feat/roman-wheel-node
gh pr create -R SynerGro-AI/Seraphina.AGIv1.0.8 --base main --head feat/roman-wheel-node \
  --title "feat: Roman Wheel Node claim gate (vendored roman-wheel-node 1.0.0)" \
  --body-file ../PR_BODY_seraphina_feat-roman-wheel-node.md
