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
