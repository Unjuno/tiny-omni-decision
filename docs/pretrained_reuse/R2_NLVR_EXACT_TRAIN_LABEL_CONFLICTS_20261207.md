# NLVR exact TRAIN input/label conflicts — 2026-12-07

## Finding

A bounded follow-up checked the two contradictory train examples previously
flagged in the metadata audit against the publisher's pinned train image tree.
For each pair, the text, structured representation, and all six associated PNG
permutation blobs are identical, while the published labels are opposite.
Each row has one recorded validator. The representative PNG and structured
representation agree on `true` for both statements:

- `2274-1` / `2274-2`: the image contains two black blocks and one yellow block;
  “There is 1 yellow block” is true.
- `2938-1` / `2938-2`: all three tower bases are yellow squares;
  “The bases of the three towers are all the same” is true.

This confirms two exact input/label contradictions in the publisher TRAIN
split. It does not establish which annotation process introduced them or
validate the rest of the labels. Neither row was changed. Quarantine both
complete original-presentation parent groups (`2274` and `2938`, eight rows
total) from any future train/validation construction. Do not train on the
conflicting pairs or use either label as an adjudicated target.

## Provenance and scope

- Source revision: `lil-lab/nlvr@18924841aa96d519cfb8584f0945350f07a6d860`.
- Publisher train JSON SHA-256:
  `4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2`.
- Publisher train tree JSON SHA-256:
  `5fa9a75f59d80d592ded36dc5c7208674f0ca9c6e18740cbd8c81d4c3a61ef2e`.
- Representative image 2274 SHA-256:
  `6a1f33252f95fe384f321636865c17cd3f44318542c92b75697a4a4ea6987af8`.
- Representative image 2938 SHA-256:
  `64369873906a16e2f04450f03475be2577193715f76b9103107026a211fae651`.
- Aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-conflict-image-audit-20261207-attempt-01\audit-confirmed.json`
  (SHA-256 `f9a849e936652be43596a51cf689276193ce220f3614dc155cc3c1392ce0fe9a`).

The pinned source README says the identifier suffix `m` is the original
presentation position and describes the six PNG permutations for each
example. It also recommends splitting by original presentation to prevent
permutation leakage. The audit therefore quarantines the full parent groups,
not only the two individual records. Only publisher TRAIN metadata and these
four TRAIN images were accessed. Publisher development/test examples,
evaluation labels, model weights, GPU, and sealed audit were not accessed.
No fitting occurred.

Reproduction command (use a new output filename; the receipt is immutable):

```powershell
python -m scripts.audit_nlvr_conflicting_train_labels `
  --train-jsonl C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train.json `
  --train-tree-json C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-attempt-01\train-tree.json `
  --image-root D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-conflict-image-audit-20261207-attempt-01 `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\nlvr-conflict-image-audit-20261207-attempt-01\new-attempt.json
```

Code and CPU tests:
[`audit_nlvr_conflicting_train_labels.py`](../../scripts/audit_nlvr_conflicting_train_labels.py),
[`test_audit_nlvr_conflicting_train_labels.py`](../../tests/test_audit_nlvr_conflicting_train_labels.py),
and the [machine-readable manifest](../../manifests/pretrained_reuse/nlvr-exact-train-label-conflicts-20261207.json).

## Data-quality consequence

The prior NLVR metadata screen also found an 84.42% train-fitted development
accuracy from the original presentation-position field, while that metadata
is forbidden model input. These two confirmed label conflicts add another
reason to keep the generated development score exploratory. Before a new
visual Decision fit, quarantine the two parent groups, freeze a
position-balanced parent-group split, verify serialized model inputs exclude
presentation IDs/order, and report position-only and majority baselines. The
source has one recorded validator per item and no writer identity, so it
cannot establish independent human agreement or broad natural-image quality.

Sources: [pinned NLVR train README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md),
[pinned train JSON](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/train/train.json),
and [original NLVR task paper](https://yoavartzi.com/pub/slya-acl.2017.pdf).
