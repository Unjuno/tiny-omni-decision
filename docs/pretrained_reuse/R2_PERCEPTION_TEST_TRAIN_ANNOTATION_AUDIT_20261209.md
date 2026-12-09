# Perception Test TRAIN Annotation Audit (2026-12-09)

## Scope and provenance

Audited only the official TRAIN annotation archive from
`google-deepmind/perception_test@3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.
The pinned ZIP is 26,247,728 bytes, SHA-256
`9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78`, and
contains one `all_train.json` member (132,417,530 uncompressed bytes). The
publisher's repository states CC BY 4.0 for dataset materials and Apache 2.0
for software. See the [pinned repository](https://github.com/google-deepmind/perception_test/tree/3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf)
and [dataset paper](https://arxiv.org/abs/2305.13786).

No media, validation/test annotations, model, GPU, or paid compute was used.
Raw question and reasoning text were held in memory for aggregate statistics
only; the receipt contains no source question strings. Full aggregate receipt:
`C:/CodexArtifacts/pretrained-reuse-r2-local/perception-test-train-annotation-audit-20261209-attempt-01/aggregate.json`
(SHA-256 `c9e9f8db498b1a01592de35f08c2439620c22f98c40eab09ff686fa1b024cdb5`).

## Findings

| TRAIN annotation family | Videos | Annotation rows |
| --- | ---: | ---: |
| Object tracking | 2,184 | 35,373 |
| Action localization | 2,135 | 13,644 |
| Sound localization | 2,149 | 25,757 |
| Multiple-choice QA | 1,955 | 7,392 |
| Point tracking | 28 | 1,758 |
| Grounded QA | 586 | 1,176 |

All 2,184 records identify themselves as TRAIN, and top-level video IDs match
their metadata IDs. All 7,392 multiple-choice items have three options, a
valid target, nonempty question/reasoning, and no duplicated normalized
options. Answer positions are close to balanced (2,503 / 2,495 / 2,394).
Temporal frame/timestamp checks found no structural ordering warnings.

This is a structurally rich historical source, but it is **not a candidate to
reopen for another fit**. The controlling
[`2026-10-29 source-task disposition`](R2_PERCEPTION_SOURCE_TASK_DISPOSITION_20261029.md)
already forbids further validation-guided tuning on the current
Perception-Test task because its constructed labels and audio interventions
did not establish reliable joint audio/video necessity. This TRAIN-only audit
does not reverse that decision and does not establish general multimodal
Decision quality or 95–98% performance. Task rows are correlated within
videos and grouped performance identity remains unavailable in this archive.

### Data-quality cautions

- There are 132 normalized exact question strings. A text-only majority
  predictor by exact question reaches 39.85%, above 33.33% chance; global answer
  position majority is 33.86%. This is evidence of prompt/label shortcuts,
  though below the publisher's 47% train-frequency baseline on its validation
  set reported in the paper. These are different calculations/splits and are
  not directly comparable as a model benchmark.
- The paper describes grouping by `(script_id, participant_id)` to keep the
  same performance/camera variation within one split, but those keys are absent
  from downloaded per-video metadata. We therefore cannot independently
  reconstruct the group split from this archive alone.
- Action and sound label support is imbalanced; the weakest classes have only
  a few annotations. Aggregate row count must not be mistaken for balanced
  effective sample size.
- Annotation structure is not semantic correctness. We have not reviewed
  media-grounded labels, timestamp alignment, or whether both audio and video
  are necessary for any target.
- The paper reports annotator/reviewer checks for tracking/localization and
  multi-rater plus ambiguity review for QA. Those are source-process claims,
  not an independent audit here.

## Disposition

This is an additive **TRAIN annotation integrity receipt only**. It does not
admit Perception Test for fitting, select a task, or permit more use of its
already-exposed validation. The group's audit found invalid time-boundary
records and a strong sound-class-only prior for the proposed visibility target;
the later 2026-10-29 disposition is controlling. Keep the dataset and prior
artifacts unchanged. Continue searching for a fresh, rights-cleared,
group-disjoint task source. Only fresh R1/R2 evidence may justify a new fit,
shared Lens, or merge experiment.

## Reproduction

The committed audit code is `scripts/pretrained_reuse/audit_perception_test_train_annotations.py`
with `tests/test_audit_perception_test_train_annotations.py`. Ruff and the
targeted four-test suite pass. Run the script against the pinned archive to
recreate the aggregate receipt; the script refuses modified bytes or output
overwrite. Compact source/result provenance is in
`manifests/pretrained_reuse/perception-test-train-annotation-audit-20261209.json`.
