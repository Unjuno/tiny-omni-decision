# LibriSpeech residual independent-group support — 2026-12-10

## Finding

The pinned LibriSpeech `train-other-500` metadata has **no remaining chapter**
that is disjoint from both (a) the existing source-clean cohorts and (b) the
previously selected 359 chapters on all four source identity fields: reader,
project, Gutenberg book, and normalized title. The official baseline exclusion
includes `train-clean-100`, `train-clean-360`, `dev-clean`, and `dev-other`.
This is the relevant result for a new source-independent evaluation.

As a sensitivity analysis only, if the already exposed `dev-clean` and
`dev-other` subsets are not excluded, 35 raw chapters remain. Greedy selection
under the same four-key disjointness rule retains only 14 independent groups
(14 distinct readers, projects, books, and normalized titles). This weaker
condition is not a clean fresh holdout because it permits prior dev exposure.

| Exclusion rule | Raw remaining chapters | Independent groups | Reader/project/book/title counts |
|---|---:|---:|---:|
| Official baseline + prior 359 selected chapters | 0 | 0 | 0 / 0 / 0 / 0 |
| Sensitivity: clean train only + prior 359 selected chapters | 35 | 14 | 14 / 14 / 14 / 14 |

The earlier 352-item four-choice evaluation remains a development diagnostic.
Its reported low performance is not evidence of a general audio ceiling, and
the residual-source result does not prove that all LibriSpeech audio was used.
It establishes only that this pinned chapter inventory has no extra groups
meeting the present conservative identity gate. New audio evaluation needs a
different admitted source or independently documented groups.

## Reproduction and scope

The audit regenerates the seed-17 selected 359-row table from the pinned
`CHAPTERS.TXT`, checks exact equality against the frozen external selection,
then applies the four-key exclusion rule. It reads metadata only; it does not
read transcripts or audio, reopen evaluation examples, load predictions or a
model, train, use a GPU, or access a sealed audit.

```powershell
python -m scripts.pretrained_reuse.audit_librispeech_other500_residual_group_support `
  --chapters D:\CodexArtifacts\librispeech-train-clean-360-extracted-20261204-attempt-01\LibriSpeech\CHAPTERS.TXT `
  --selected-rows D:\CodexArtifacts\librispeech-other500-group-support-20261209-attempt-02\selected-candidate-rows.json `
  --group-support D:\CodexArtifacts\librispeech-other500-group-support-20261209-attempt-02\group-support.json `
  --output C:\CodexArtifacts\librispeech-other500-residual-group-support-20261210-attempt-01\result.json
```

- `CHAPTERS.TXT` SHA-256: `2e9db25c250a143b031ca003180acfce84b364e31fbc79250e306303e6f25306`.
- Prior selected rows SHA-256: `c7ceed9f7214ddd3711abe73f01f9088812f9b1d4fbaae29c699cb3999295371`.
- Prior group-support receipt SHA-256: `5d9f3f590bb6f02b0d3ae81a76d9955b3c4b5914bfa31a949eaed85af35bd2f4`.
- New result: `C:\CodexArtifacts\librispeech-other500-residual-group-support-20261210-attempt-01\result.json`.
- Result SHA-256: `04a91cdd09c0cce7de52db7351b5ed23ba6a7313ac453446c77a943922a24fae`.
- Script SHA-256: `c2f9b6d06d9017bb7b66468e84e1ecdb1e4560cc77bbeeca7834032f79856f51`.
- Focused tests: 2 passed; Ruff passed.
- CPU metadata-only analysis; no GPU or paid compute.

No source or model is admitted by this audit. No existing data, evaluation,
checkpoint, or run was modified.
