# R2 IntPhys task-validity disposition (2026-12-01)

## Decision

Do not spend more local storage or feature-extraction time on the four-shard
IntPhys coverage experiment for the current supplied-option Decision objective.
The source is rights-cleared and its archive/media identity is unusually well
audited, but all 15,000 training labels are `is_possible=true`. The only
possible/impossible diagnostic currently reported is a previously inspected
development set of 360 videos / 90 matched scene groups, where the 8-frame
readout achieved 50.0% Accuracy and 0.492 ROC-AUC. The matched 16-frame arm
achieved 50.6% Accuracy and 0.487 ROC-AUC; the paired scene intervals span no
reliable improvement. Neither result justifies treating more positive-only
examples as supervised evidence for the two-choice decision.

This is a data/task gate, not a claim that video representation learning or
IntPhys is generally ineffective. A self-supervised next-feature study could
still answer a separate representation question, but it cannot establish the
current objective's calibrated possible/impossible Decision quality. Do not
reopen the exposed development set or hidden test to select that study.

## Verified evidence from the parallel data branch

The official source screen reports CC BY 4.0 and 15,000 positive-only train
videos across four immutable shards. Their pinned sizes and MD5 values are:

| Shard | Bytes | Publisher MD5 |
|---|---:|---|
| train.1 | 37,016,506,106 | `3428bcf398441a489111528634530212` |
| train.2 | 37,111,037,048 | `47dc1c3578e079584f4e3b5b8ab8304b` |
| train.3 | 37,146,175,637 | `389782958ad058f7a7e1db2b07748259` |
| train.4 | 37,379,611,745 | `7d345eaa3a33d2abc4a75442eefb277a` |

The separate `codex/r2-intphys-fulltrain-stream-20261128` branch reports
verified archive structure for all four shards, 3,750 videos per shard, and
exactly 100 scene/depth/mask frames per video. Its global identity checks
report zero overlap across shards for source ID, canonical status, full RGB
sequence, sampled PNG frames, decoded pixels, and normalized VideoPrism input.
The source does not provide verified parent-scene IDs, so this does not prove
that all 15,000 videos are independent scenes. No shard was extracted or
reprocessed in this follow-up; those artifacts and reports remain on their
original branch.

The prior fixed development comparison used the same 360 rows for 8- and
16-frame readouts. It records 2,000 scene-group bootstrap replicates, seed 17;
the Accuracy interval for 16-frame minus 8-frame was `[-0.0083, 0.0194]`, and
the ROC-AUC interval was `[-0.0151, 0.0026]`. This is already exposed
development evidence, not an independent quality estimate.

## Consequence for data selection

The four-shard source is high-integrity but does not add negative examples or
new labeled outcome support. The next data candidate must have a fixed
operational Decision target, both meaningful option outcomes in training,
verified source/scene groups, and an evaluation split that has not already
selected a checkpoint. For Physion++ specifically, the existing blinded
human-observability review is still incomplete; simulator labels and model
errors cannot replace that review. Do not use it for a new fit until the
observability gate is resolved.

The RoboCasa experiment in this branch remains separate evidence: its
multi-output/action heads are useful implementation diagnostics, but action
vectors and simulator-derived stages do not substitute for valid two-choice
physical outcomes or calibrated general supplied-option decisions.

## Provenance and preservation

This note reconciles existing files from the pinned parallel branch; it ran no
model, did not access development or sealed labels, and did not modify any
IntPhys archive, cache, checkpoint, receipt, or worktree.

- [IntPhys four-shard preflight](https://github.com/Unjuno/tiny-omni-decision/blob/codex/r2-intphys-fulltrain-stream-20261128/docs/pretrained_reuse/R2_INTPHYS_TRAIN_COVERAGE_PREFLIGHT_20261128.md)
- [Shard 3 integrity report](https://github.com/Unjuno/tiny-omni-decision/blob/f98d9e50942308f11ed40b12511ed341003a4ec7/docs/pretrained_reuse/R2_INTPHYS_SHARD3_TRAIN_INTEGRITY_20261129.md)
- [Shard 4 and global identity report](https://github.com/Unjuno/tiny-omni-decision/blob/73bbc48fea54b85c94873866bde41571e99b3e07/docs/pretrained_reuse/R2_INTPHYS_SHARD4_TRAIN_INTEGRITY_20261130.md)
- [Frame-count comparison](https://github.com/Unjuno/tiny-omni-decision/blob/codex/r2-intphys-patha-20261127/docs/pretrained_reuse/R2_INTPHYS_FRAME16_PATHA_RESULTS_20261127.md)
