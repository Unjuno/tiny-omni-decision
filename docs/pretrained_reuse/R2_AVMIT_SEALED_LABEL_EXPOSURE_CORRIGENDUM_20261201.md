# AVMIT sealed-label exposure corrigendum — 2026-12-01

## Disposition

The AVMIT partition called `sealed_audit` in the November 10 SAVC development
experiment is **no longer blind for annotation-label analysis**. This
corrigendum does not say that a model was fitted, selected, or scored on those
5,534 examples. It records a later source-label audit whose full eligible pool
included the identifiers assigned to that prior sealed partition.

Do not use that AVMIT partition as an untouched audit or as a new quality gate.
Keep the historical SAVC checkpoints and reports unchanged. They remain
development results on the fixed train/calibration/development split described
in the original protocol.

## Evidence and scope

The exposure is established without opening the prior `sealed_audit.jsonl`,
reading its rows, or loading any sealed feature record:

1. The November 10 AVMIT metadata gate records the source annotation file
   SHA-256 as
   `0a4c607b99acb248e30d3c3eb29ab074ac668989e02518459530b4de6994ded9` and
   freezes an eligible source pool of 54,559 clips. Its four partitions are
   38,231 train + 5,284 calibration + 5,510 development validation + 5,534
   sealed audit = 54,559.
2. The November 30 source preflight records the same SHA-256 for
   `video_ratings.csv`, skips the publisher's 960 public-test filenames and
   source `validation` rows, then processes 54,559 source-training rows.
   Its input file and eligibility count therefore match the earlier pool.
3. The pinned November 30 implementation iterates with `csv.DictReader`,
   then uses the eligible rows' `r1`, `r2`, `r3`, `AVMIT_label`, and `MIT_label`
   fields to aggregate agreement and per-label counts. It did not consult the
   November 10 AVMIT partition allowlists before those reads.

Because both audits used the identical annotation-file hash and the same
54,559-row eligible pool, the November 30 aggregation included the 5,534
rows assigned to the prior project `sealed_audit`. The values were used for
dataset-level label-support and agreement summaries, not model training,
checkpoint selection, calibration, or prediction scoring.

## Important parser-scope correction

The November 30 report said that public-test and source-validation labels were
skipped “before target access.” The code proves a narrower statement:
`csv.DictReader` first materializes a complete row dictionary, including vote
and class columns; the filename and `video_location` checks then skip those
values before the audit uses or emits them. Therefore test/validation target
values were not aggregated or serialized, but they were transiently
materialized by the parser. Do not interpret the earlier wording as proof that
those columns were never parsed.

The November 30 audit did not open the prior sealed manifest, feature archive,
or sealed feature payloads, and did not score a model on the sealed rows. The
exposure is specifically the public source annotations aligned to those
reserved IDs. This distinction preserves the provenance of the prior model
run while closing the blind-label status of its sealed split.

## Containment and follow-up

- Mark the prior AVMIT sealed partition `EXPOSED_TO_SOURCE_LABEL_AUDIT`; never
  report it as untouched or use it for blind evaluation, model selection,
  temperature fitting, or hyperparameter comparison.
- Do not inspect the old sealed manifest or features to “confirm” this result;
  the matching source hash, eligibility count, partition totals, and audited
  code path suffice.
- Keep the 2026-11-10 fitted SAVC result as historical development evidence;
  do not rerun it or change its checkpoints.
- Any future AVMIT data pass must fail closed on an explicit non-sealed
  filename allowlist before parsing annotation values. The 2026-11-30 source
  label statistics remain historical and must not be represented as a
  sealed-blind screen.
- Seek a different, independently collected and rights-admitted source for a
  fresh AV evaluation. No such source is admitted by this corrigendum.

## Reproduction evidence

- Earlier split and row totals: [AVMIT metadata gate at
  `ee73b8b7`](https://github.com/Unjuno/tiny-omni-decision/blob/ee73b8b7/docs/pretrained_reuse/R2_AVMIT_METADATA_GATE_20261110.md).
- Later source-label audit:
  [AVMIT train data preflight](R2_AVMIT_TRAIN_DATA_PREFLIGHT_20261130.md),
  annotation CSV SHA-256 as above, and its source code
  `scripts/pretrained_reuse/audit_avmit_annotations.py`.
- No model, GPU, or feature payload was accessed for this scope reconciliation.
- The old `sealed_audit.jsonl` was not opened, counted, or hashed for this
  reconciliation.
