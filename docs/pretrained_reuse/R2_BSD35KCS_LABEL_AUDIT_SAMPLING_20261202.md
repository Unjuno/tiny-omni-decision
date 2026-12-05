# BSD35k-CS blinded label-review sampling — 2026-12-02

## State

`SAMPLE_FROZEN; REVIEW_NOT_RUN; CORPUS_NOT_ADMITTED_FOR_FIT`.

Before fitting, the repository now freezes a seed-17 audio-only label-review
sample from the pinned, license- and identity-filtered BSD35k-CS candidate.
The deterministic rule chooses one clip per uploader within each class and
selects at most 20 uploaders per class. It selected 457 recordings: 20 from
each of 22 classes and all 17 available independent uploaders for `is-w`.
The 457 review IDs are reserved from fitting.

This is a sampling protocol, not a result about label accuracy. The acquired
audio has not yet been reviewed. A later blind package must hide source class,
uploader, title, tags, description, license URL, and file ID; reviewers will
receive the taxonomy descriptions and an ambiguous-or-other choice. Two
independent audio-only judgments and adjudication are required. A 20-per-class
screen can surface gross errors, but cannot certify 95–98% label correctness.
The source taxonomy has overlapping boundaries; preserve ambiguous/out-of-scope
responses and consult the [taxonomy boundary review](R2_BSD35KCS_TAXONOMY_BOUNDARY_AUDIT_20261203.md).

## Reproduction

- Selector: `scripts/pretrained_reuse/select_bsd35kcs_label_audit_sample.py`
- Tests: `tests/test_select_bsd35kcs_label_audit_sample.py`
- Inputs: pinned BSD35k-CS metadata SHA-256 `b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51`; BSD10k reference metadata SHA-256 `c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1`
- Seed: `17`; maximum per class: `20`; unique uploader within each class
- Ordered ID hash: `068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e`
- Full internal selection (IDs, labels, uploaders): `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-label-review-plan-20261202-attempt-02\selection.json`; SHA-256 `40beab12d6478d3925837104ee34a4e9e82a3027f849c46825c1db8a6a393029`
- Compact receipt: `manifests/pretrained_reuse/bsd35kcs-label-review-sample-20261202.json`

No audio, feature, model, GPU, evaluation, or sealed data was accessed to
select the sample. Selection uses only pinned metadata and a deterministic
hash ranking. The separate attempt-07 media acquisition remains live. This
sample is not considered reviewed until the independent judgments and
adjudications have actually been recorded.

## Blind package preparation

[`build_bsd35kcs_blind_review_package.py`](../../scripts/pretrained_reuse/build_bsd35kcs_blind_review_package.py)
prepares two independently ordered reviewer sheets and opaque audio filenames
after acquisition is complete. The input may be the full candidate corpus or a
separately acquired explicit-ID subset containing the exact frozen review
sample. It fails closed unless the run is `COMPLETE`, the scoped validator
receipt is `PASS` for the same media-manifest hash, the frozen selection
artifact and ordered IDs match their recorded hashes, and each selected audio
file matches its manifest SHA-256. It also checks the pinned BST taxonomy
archive member before including the class descriptions.

The reviewer package contains no source IDs, source labels, uploader names, or
per-file source hashes. The mapping and per-file hashes go to a separate
restricted key path. Both destinations must be new; the utility never edits
the acquisition or selection artifacts. It does not conduct the human review
or admit the corpus for fitting. Example command after a future completed and
validated acquisition:

```powershell
python scripts/pretrained_reuse/build_bsd35kcs_blind_review_package.py `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07 `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-corpus-validation\validation.json `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-label-review-plan-20261202-attempt-02\selection.json `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-metadata-audit-20261202-attempt-01\metadata.zip `
  --reviewer-package D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-review-v1 `
  --restricted-key D:\CodexArtifacts\pretrained-reuse-r2-local\restricted\bsd35kcs-review-key.json
```

The acquisition utility accepts `--include-ids-file` for an explicit subset;
the validator accepts the same IDs with `--ids-file` and records
`validation_scope: explicit_id_subset`. Requested IDs must still belong to the
pinned CC0/CC BY eligible candidates. This permits the frozen review sample to
be audited before the sorted full-corpus acquisition reaches its last sample
ID; it does not alter that full-corpus run or the frozen sample. The separate
review acquisition must use new D: input and output paths. The package builder
checks that the subset run's sorted selected-ID hash matches the complete
frozen sample, so a shorter or modified subset cannot be presented as the
preregistered review.

### Frozen review-subset acquisition

The 457 selected IDs have an external, hash-bound acquisition input at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-review-acquisition-20261203-attempt-01\selected-ids.txt`
(SHA-256 `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`).
Its source `selection.json` remains unchanged and hash-bound above. At input
preparation, D: had 197.7 GiB free and the separate output directory did not
exist. The new sample-only acquisition, validation, and review destinations
are:

```powershell
$ids = 'D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-review-acquisition-20261203-attempt-01\selected-ids.txt'
$subset = 'D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-review-audio-20261203-attempt-01'
python scripts/pretrained_reuse/acquire_bsd35kcs_licensed_audio.py `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-metadata-audit-20261202-attempt-01\metadata.zip `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd10k-metadata-audit-20261201-attempt-01\metadata.zip `
  --output $subset --include-ids-file $ids
python scripts/pretrained_reuse/validate_bsd35kcs_audio_corpus.py `
  $subset `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-metadata-audit-20261202-attempt-01\metadata.zip `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd10k-metadata-audit-20261201-attempt-01\metadata.zip `
  --ids-file $ids `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-review-audio-20261203-attempt-01\validation.json
```

After the subset run reaches `COMPLETE` and validation passes, invoke the blind
package builder with `$subset`, its `validation.json`, the frozen `selection.json`,
and the pinned BSD35k-CS metadata archive. Keep the restricted key separate
from the reviewer package. The parallel review-subset acquisition is separate
from the existing full acquisition and does not modify or resume it.

The package builder has CPU-only tests for blinded outputs, full-corpus and
explicit-subset receipts, partial-run rejection, mismatched IDs, and
no-overwrite behavior. It has not been run against acquired review media; the
review remains not run and no labels have been manually verified.

When both reviewers return complete sheets, use
[`score_bsd35kcs_blind_label_review.py`](../../scripts/pretrained_reuse/score_bsd35kcs_blind_label_review.py)
with the restricted key. It fails on missing/duplicate/unknown IDs, invalid
class codes, missing confidence, or unexplained ambiguous responses. Its
restricted report includes per-reviewer agreement with the publisher label by
source class, ambiguous rates, a confusion table, inter-rater raw agreement,
nominal Cohen's kappa, and IDs requiring adjudication. Agreement with creator
labels is descriptive audit evidence, not accuracy against verified ground
truth; the report does not admit data for fitting. Four tests cover counts,
agreement, ambiguity and fail-closed inputs.

### 2026-12-03 execution result

The separate frozen-ID acquisition completed and was validated against the
pinned metadata. The frozen selection remains all 457 IDs with the original
seed, ordering, and hashes. Four selected WAVs exceed the acquisition's strict
30-second cap by a small amount; they are recorded as duration exclusions, not
replaced. The validator passed for 453 actual media files, with 453 unique
media hashes and zero duplicate hashes across its uploader-group folds. The
class-level count loss is explicit, and a full 457-record audio review is not
yet possible.

The review-package builder retains every frozen ID in the restricted key,
marks the four unavailable items with their validated duration-exclusion
reason, and creates reviewer sheets for the 453 available recordings. The
public package contains 453 audio files and no source IDs, labels, or uploader
names. Its manifest records `sample_count: 457`, `reviewable_count: 453`, and
`duration_excluded_count: 4`. This is a partial blind label audit; it must not
be reported as a completed 457-record review. The package has not been
reviewed: both reviewer sheets remain blank, and no training or model
evaluation has used these reserved items.

External artifacts (D:):

- Acquisition: `bsd35kcs-blind-review-audio-20261203-attempt-01`; media
  manifest SHA-256
  `170e2bb40d065a49fcb6faf753c299e0a608cd0a34d02f91274204b4aff93ac1`.
- Validation: `bsd35kcs-blind-review-acquisition-20261203-attempt-01/validation-explicit-subset.json`;
  SHA-256
  `2acd6f7a7cc95999a76ad9130130d826662525c8e3da483b3a0069cb54dbaac2`;
  status PASS; 453 examples; 4 duration exclusions.
- Reviewer package: `bsd35kcs-blind-review-package-20261203-attempt-01`;
  package manifest SHA-256
  `5ac0dc61a430f750402eeefd2ac034d411f064cc514f1130d2f53a07b4295bb41`;
  audio SHA-256 set `a9610c285a23b338a2c200d4310fa012546741870c8f25c59f33a576d64a5350`.
- Restricted mapping key is stored separately at
  `bsd35kcs-blind-review-restricted-20261203-attempt-01/restricted-key.json`;
  SHA-256 `3f7f33283856b44a39dd4783b1d69308efd0c886783424a65e65f275ade5f701`.
- Ordered frozen sample ID hash remains
  `068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e`.

The separate full-corpus acquisition is an independent process and was not
modified. No sealed evaluation data, model, checkpoint, or GPU was used.
