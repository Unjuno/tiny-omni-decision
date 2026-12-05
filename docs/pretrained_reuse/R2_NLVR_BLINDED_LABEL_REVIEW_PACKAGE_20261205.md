# NLVR v1 blinded label-review package — 2026-12-05

## Purpose and current state

Prepared two independent local review forms for a reproducible sample of
publisher TRAIN only. Each form shows one scene image and its statement, hides
the publisher label, original identifier, presentation slot, filename, and
structured representation, and lets a reviewer save/export judgments without
network access. The two forms show the same cases in separately randomized
orders and use distinct opaque item aliases. **No reviewer has submitted
judgments yet.** This package therefore provides no label-quality result and
does not admit NLVR for fitting.

The random sample is 48 conservatively grouped TRAIN components selected
uniformly without replacement with seed `20261205`, with one row selected
uniformly from each selected component. This is a component-balanced review,
not a row-weighted estimate of all 12,410 labels. The selection was limited to
the frozen internal training side. At most one row per component is shown, so
the same source presentation, normalized sentence, structured scene, and
exact image content cannot expose a sibling's original slot within a form.
The already known conflict examples were neither removed nor enriched; any
that happen to be selected remain part of the random sample.

Review choices are True, False, or Ambiguous, plus confidence and optional
notes. Reviewers should work independently and should not see the restricted
key or each other's submitted forms. A future analysis must report reviewer
agreement and agreement with publisher labels separately, preserve ambiguity,
and keep the original labels unchanged. The sample is suitable for a focused
provenance check; it is not large enough to establish broad population quality
or writer-independent reliability.

## Frozen source and selection

- Source: `lil-lab/nlvr` revision
  `18924841aa96d519cfb8584f0945350f07a6d860`.
- TRAIN JSON SHA-256:
  `4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2`.
- TRAIN tree object: `59c841ba74f0182b85c428e97f6f4b69c8846ffd`.
- Split-assignment SHA-256:
  `cc55372fd58793601134709adfab4303b62206362d6c5b028f4990d731a2dd34`.
- Sample seed: `20261205`; component count: 48; image selection: publisher
  `k=0` PNG, with size and Git blob SHA-1 verified against the pinned tree.
- Downloaded TRAIN media: 48 images / 154,234 bytes.
- No development/test/sealed-audit data, model, GPU, or fitting was used.

## Local artifacts and privacy boundary

All artifacts are local and outside Git at
`C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\`.

- Reviewer A: `reviewers\reviewer-A.html`, SHA-256
  `f6291569249c4286845042c5e63558e2a3c3872f0c5e6a0834c42529d876eef4`.
- Reviewer B: `reviewers\reviewer-B.html`, SHA-256
  `aab79da3f4fb37683c5085893fe04f9bd77916e5e4b2e91c070b9a1b98577c3d`.
- Public package receipt: `reviewers\reviewer-package-receipt.json`, SHA-256
  `38d6a29bb2f2cdcbf216e4f429a67cffbc336c4a63620057c4cb7b014354176c`.
- Restricted key: `restricted-key.json`, SHA-256
  `50e0065c46067a40e4f2ec6f580e350465676c28dec221b6bf25d046ad0ba67e`.
- Recomputed audit receipt: `audit.json`, SHA-256
  `91098fcfd287c1e5c6cecd27404d69af8b4dab5857a95dd56e2748d683e37970`.

The restricted key maps aliases to sample identifiers, original positions,
component IDs, and the publisher labels. Keep it separate from both reviewers
and their response files until both forms are complete. Do not commit or
distribute it. The package generator refuses to overwrite output directories,
recomputes the frozen split, validates source media against the Git tree,
keeps the key outside the reviewer directory, and generates offline HTML.

## Reproduction and validation

```powershell
python scripts/pretrained_reuse/audit_nlvr_train_quality.py `
  --train-json C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train.json `
  --train-tree C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train-tree.json `
  --output C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\audit.json

python -m scripts.pretrained_reuse.build_nlvr_blind_label_review `
  --train-json C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train.json `
  --train-tree C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train-tree.json `
  --audit-receipt C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\audit.json `
  --reviewer-dir C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\reviewers `
  --restricted-key C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\restricted-key.json

python -m scripts.pretrained_reuse.score_nlvr_blind_label_review `
  --reviewer-dir C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\reviewers `
  --reviewer-a-csv C:\path\to\reviewer-A-responses.csv `
  --reviewer-b-csv C:\path\to\reviewer-B-responses.csv `
  --restricted-key C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\restricted-key.json `
  --output C:\CodexArtifacts\nlvr-blind-label-review-20261205-attempt-02\score.json
```

The scorer at `scripts/pretrained_reuse/score_nlvr_blind_label_review.py`
validates both complete response forms before opening the restricted key,
checks the key hash against the package receipt, and reports reviewer
raw agreement and three-class Cohen's kappa, agreement with publisher labels
when determinate, ambiguity, and a component bootstrap interval. Tests verify
that incomplete forms fail before the key is opened and scoring does not
rewrite labels. The relevant CPU
tests and Ruff checks pass. Artifact-level verification confirmed 48 entries
per form, no source identifiers/position/final labels in reviewer HTML, inline
image hashes match the restricted key, the key is outside the reviewer
directory, and both embedded JavaScript blocks pass `node --check`.

## Next gate

Two independent people must complete their own form without viewing the key or
the other reviewer's responses. Only then should the scorer compare judgments
with publisher labels and calculate component-level uncertainty. Until that
happens, the source remains `NOT_ADMITTED_FOR_FIT_PENDING_LABEL_PROVENANCE_REVIEW`.

## Primary sources

- [Pinned NLVR v1 format README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md)
- [Suhr et al., *A Corpus of Natural Language for Visual Reasoning*](https://aclanthology.org/P17-2034/)
