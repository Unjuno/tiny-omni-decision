# CLEVR-4 source train-label/scene audit — 2026-11-30

## Scope

This is a data-integrity audit of the 72,010 rows in the frozen CLEVR-4 100k
source train media manifest. It does not train, select, or score a model. It
does not compute validation or sealed-audit metrics. The pinned source archive
is the CC-BY-4.0 `sgvaze/clevr4` release at commit
`cddc78fb2a8359dc958987b2c750bfdd4bfd2c73`; its 36,057,238,315-byte archive
and SHA-512 were checked by the existing source preflight. This run checked the
preflight's recorded match and archive size without hashing the 36 GB archive
again.

The audit compares each manifest ID to `clevr_4_annots.json` and
`whole_scene_data.json` from the pinned archive. Only IDs in the train media
manifest are scored. The internal held-out and official validation labels are
not included in any aggregate.

## Results

- 72,010 unique train IDs audited; ordered ID hash:
  `cc0c59c90ab363e46abfabd5910f7eab06d79c418da52650d741436f3df0d96c`.
- All 72,010 count labels equal the number of objects in their scene record.
- All color, shape, and texture labels agree with every corresponding object
  attribute in their scene record.
- Count support is 6,815–7,514 examples per class across counts 1–10.
- Color, shape, and texture support is also close to balanced: every class has
  7,081–7,370 examples.
- No training ID was duplicated or missing from either source JSON.

The resulting machine-readable receipt is kept outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2\clevr4-source-train-label-audit-20261130-attempt-02\train-audit.json`.
The reusable audit and regression tests are
[`audit_clevr4_source_train_labels.py`](../../scripts/pretrained_reuse/audit_clevr4_source_train_labels.py)
and [`test_audit_clevr4_source_train_labels.py`](../../tests/test_audit_clevr4_source_train_labels.py).

## Interpretation and next data decision

This train partition gives no evidence of count-label corruption, ambiguous
scene targets, or severe class imbalance. That narrows the weak count results
toward visual representation/readout limits, small-object/crowding difficulty,
or a mismatch between the synthetic taxonomy task and the intended product
task. It does **not** establish that adding more examples cannot help: the
existing 8,424-image and 72,010-image runs do not form a controlled learning
curve on an untouched common validation set, and their validation exposure
differs.

The existing 72,010-image DINOv2 run reported 67.48% count accuracy on its
8,002-image internal development set. This set has already been used for
checkpoint selection and comparison. The later 1,000-image selector and
5,296-image reporting subset were drawn from that same exposed pool; neither
is a fresh blind test. Existing VideoMAE count results on those subsets are
also development diagnostics, not independent confirmation.

CLEVR-4 is useful for checking static visual attributes and object counting.
It does not supply speech, drawing, action, future-prediction, or aligned
cross-modal consistency targets. Therefore it cannot justify the proposed
multi-output world-representation architecture by itself. Before adding
modality-specific branches/losses, the data path must identify repeated
underlying scenes or events with aligned input streams and independently
grounded targets for each output. Missing targets need masked losses, not
synthetic negatives. Evaluation must measure each task separately and verify
that both inputs are necessary where fusion is claimed.

No new architecture or training run is justified by this audit alone. The
next useful data work is a rights-and-group-split-qualified source with real
aligned video/audio/action or sensor signals and meaningful task labels, plus
a frozen task protocol. If that source gate fails, retain the current frozen
Path A work and report the missing supervision rather than manufacturing
multi-task labels from the same image taxonomy.

## Reproduction

```powershell
python scripts/pretrained_reuse/audit_clevr4_source_train_labels.py `
  --archive C:\CodexArtifacts\pretrained-reuse-r2\clevr4-100k-videoprism-v0\clevr_4_100k_v1.full.zip `
  --train-manifest C:\CodexArtifacts\pretrained-reuse-r2\clevr4-100k-index-seed17-media-hashed-v1\train-media-manifest.jsonl `
  --archive-preflight C:\CodexArtifacts\pretrained-reuse-r2\clevr4-100k-videoprism-v0\preflight.json `
  --output D:\CodexArtifacts\pretrained-reuse-r2\clevr4-source-train-label-audit-20261130-attempt-02\train-audit.json
```

The command is CPU-only and writes a new report directory; it does not modify
the source archive, manifest, features, checkpoints, or previous reports.
