# Clotho-AQA train-data reconciliation — 2026-12-06

## Decision

`RECONCILIATION_ONLY_NO_FRESH_CLOTHO_POOL`.

The first metadata screen was incomplete as a *new-data* claim: it counted
licensed files without reconciling the project's prior Clotho model exposure or
the FSD50K source exclusion. The follow-up found that all 856 previously
admitted Clotho assets had already been used in a fitted experiment. The other
117 CC0/CC-BY assets all have uploader overlap with the project's FSD50K
training selection. Therefore Clotho-AQA provides **zero fresh assets** for
another model fit under the existing source-independence gate.

The initial seed-17 partition and query-template heuristic are retained as
audit history only; they are not valid new model-selection evidence. No model
fit or evaluation was run in this work. Audio payloads, official test labels,
and sealed-audit labels were not read. Prior Clotho results remain unchanged and
must not be retuned or replayed as fresh evidence.

## Pinned source and rights

- Official record: [Clotho-AQA dataset, Zenodo record 6473207](https://zenodo.org/records/6473207), DOI `10.5281/zenodo.6473207`, published 2022-04-20.
- Zenodo's record-level license field is `other-at`. The packaged `LICENSE.txt` states that the train/validation/test question-answer CSVs are MIT-licensed, while each audio file follows its individual Freesound license listed in the metadata CSV.
- The audio archive is 3,140,677,494 bytes and was **not** downloaded. Only train annotations, per-file metadata, and the license text were fetched. Both CSVs match the official Zenodo MD5 values.
- Only CC0 and CC-BY media were counted as potentially reusable. CC-BY attribution remains required.

The checksum-verified inputs and original metadata screen are in
`C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-data-screen-20261206-attempt-01`.
That first screen is preserved unchanged. The separate
`history-reconciliation.json` is reproduced by
`scripts/reconcile_clotho_aqa_exposure.py` and reconciles the new screen with
the prior fitted Clotho pool and the FSD50K selection. Source files remain
outside Git.

## Reconciled data evidence

| Reconciliation measure | Count |
|---|---:|
| CC0/CC-BY assets in the metadata screen | 973 |
| Previously admitted and fitted Clotho assets | 856 |
| Assets shared with that prior fitted pool | 856 |
| Remaining CC0/CC-BY assets | 117 |
| Remaining assets from FSD50K training uploaders | 117 |
| Remaining assets with no detected FSD source overlap | 0 |

The overlap check uses exact Freesound sound IDs and uploader names from the
existing project FSD50K selection. Every one of the 117 apparent additions
fails the existing uploader gate. This does not prove that non-overlapping
Freesound assets would be independent; it establishes that none of the
remaining Clotho assets currently pass this source gate.

The original screen counted 3,891 binary question groups and generated a
deterministic uploader partition. Its 355/238-group split and metadata-only
query heuristic (61.25% expected annotator agreement versus 57.95% global
majority) are preserved in the original receipt, but they used an already
exposed corpus and omitted the FSD source gate. Neither is a fresh validation
result or a reason to train. The earlier Clotho experiment also found 41.8%
2:1 annotation disagreement in its fitted pool; keep all such labels in any
future analysis rather than filtering for unanimous examples.

## Implication for model design

This source is not eligible for another fit. It cannot justify adding
specialized output branches, auxiliary losses, or cross-attention: those
mechanisms cannot repair source overlap or uncertain labels. Auxiliary tasks
are useful only when their targets are independently sourced, reliable, and
aligned with the shared representation. Conflicting or noisy task labels can
send competing gradients into that representation.

Continue the pretrained-reuse objective with a genuinely new,
rights-cleared source whose train/development identities pass the existing
reuse gate. Then start with one fixed frozen-feature Path A baseline and
predeclared query-only, modality-removal, and cross-source controls. Only
consider branches or gradient-conflict methods if those controls show a
repeatable, task-specific limitation and the new labels support the proposed
outputs.

## Reproduction

```powershell
python scripts/reconcile_clotho_aqa_exposure.py `
  --train-csv C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-data-screen-20261206-attempt-01\clotho_aqa_train.csv `
  --metadata-csv C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-data-screen-20261206-attempt-01\clotho_aqa_metadata.csv `
  --prior-eligible-json C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-admission-01\eligible-training-questions.json `
  --fsd-selection-json C:\CodexArtifacts\pretrained-reuse-r2\fsd50k-training-128-02\selection.json `
  --output C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-data-screen-20261206-attempt-01\history-reconciliation.json
```

The reconciliation tests cover prior-fit and FSD uploader exclusions plus
entity-decoded filenames. The original screen tests cover rights-class
accounting, deterministic split accounting, and preservation of a
six-response question group. Script/test hashes and receipt hashes are in
`manifests/pretrained_reuse/clotho-aqa-train-data-quality-20261206.json`.
