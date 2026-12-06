# Snapshot Serengeti frozen-feature cross-attention Path A

## Scope and status

This is a train-sites-only image-plus-text Decision pilot for the
Pretrained World Representation Reuse roadmap. It tests one shared spatial
cross-attention trunk with separate output losses for event-level species
presence and crowd-derived count. This is a task-head experiment, not a
four-modality or sensor-fusion result.

Status on 2026-12-06: the deterministic cohort and event-level split are
frozen; pinned DINOv2 and MiniLM load checks passed; extraction and training
smokes passed. Full frozen-feature extraction is running on the fixed cohort.
No quality result is claimed until all fit/development events are extracted,
the three planned readout arms complete, and prediction/checkpoint integrity
checks pass.

## Data and known limitations

The cohort uses only the publisher's train sites: 143 fit sites and 36
development sites, seed 17. It contains 2,048 balanced binary presence queries
and 992 auxiliary count queries per fold, spanning eight species. Events and
media identities are site-disjoint across fit and development, and every
event's images remain together. The exact cohort file SHA-256 is
`b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f`.

Presence negatives mean the selected species was absent from the event-level
consensus record; no new human relabeling was performed. Count queries are
included only when Dryad and LILA bins agree. That agreement is not independent
ground truth, and the 12-bin count distribution is highly skewed. Count metrics
are auxiliary and will not establish counting quality. Development is an
internal holdout of publisher train sites, not a blind benchmark. DINOv2 LVD
exact/near overlap with Snapshot Serengeti is UNKNOWN. The cohort rationale,
support tables, and source limitations are in
[`R2_SNAPSHOT_SERENGETI_MULTITASK_PILOT_COHORT_20261206.md`](R2_SNAPSHOT_SERENGETI_MULTITASK_PILOT_COHORT_20261206.md).

## Frozen representations and model comparison

- Image: `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`,
  22,056,576 frozen parameters; exact weight SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- Text: `sentence-transformers/paraphrase-MiniLM-L3-v2@4ca70771034acceecb2e72475f72050fcdde4ddc`,
  17,389,824 frozen parameters; exact weight SHA-256
  `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`.
- For each capture event, use all its images, black-mask the bottom 12%, run
  the pinned DINO processor, then average each of the 257 spatial tokens across
  event frames. The cache keeps CLS plus 256 patch tokens in fp16. Raw images
  are streamed in memory and not written to disk.
- MiniLM embeds the fixed English question-plus-candidate strings. Species
  names are mapped to readable English before encoding. Prompt templates are
  fixed in the runner; no prompt search or validation-based wording selection.
- The readout projects image and candidate tokens to width 128, uses four-head
  cross-attention from each candidate to the event spatial tokens, and has
  independent presence/count output heads. It has 231,682 trainable parameters.
- Compare `presence` only, `count` only, and `joint` (equal-weight mean of the
  two cross-entropy losses per update). Seed 17, 24 epochs, AdamW
  `lr=1e-3`, `weight_decay=1e-4`; preserve every epoch, best validation
  checkpoint, final checkpoint, and option probabilities. Selection is the
  earliest strict minimum task macro-species validation NLL. The joint arm also
  logs sampled cosine similarity between presence/count gradients on the
  shared trunk, once per epoch.

## Staged execution log

- Initial extraction attempt stopped at the pinned cohort-hash gate before
  reading media. It exposed a one-character SHA-256 transcription error in
  the previous report/manifest; those two repository records were corrected
  to the actual file hash above.
- Sequential extraction attempt stopped after 43 fit events because measured
  network throughput projected more than three hours. Its partial feature
  files are retained under the local attempt-02 output and are not used for
  model fitting.
- Batched smoke attempt processed 2 fit + 2 development events (4 images),
  produced finite `[257, 384]` fp16 features, and verified per-image hashes.
  The 1-epoch CPU readout smoke completed all three arms and exact best reload.
  Its two-query scores are plumbing checks only and are not quality evidence.
- Full extraction uses eight-event batches and twelve bounded HTTP workers in
  a fresh D-drive output. At the time of writing this section, this run is in
  progress. A remote connection reset ended the first process at 1,040 fit
  events; per-event media/feature hashes were checked and the same attempt was
  resumed with bounded retries. No event was silently skipped. Final elapsed
  time, actual transfer bytes/rate, GPU use, full validation metrics,
  site-cluster uncertainty, and comparison conclusions will be added only
  from completed artifacts.

## Integrity and interpretation rules

All fitted readouts use the same frozen train and internal development IDs,
all candidate options, and exact pinned feature hashes. Do not inspect the
publisher validation or sealed audit. DINO features were computed after
site-disjoint splitting, but pretraining overlap remains unknown, so results
cannot be described as contamination-free. The bottom-mask can remove animals
near image edges. Multiple images from one capture event are one example group,
not independent samples. Report site-grouped bootstrap uncertainty for
presence-only versus joint predictions; the selected development split also
serves model selection, so intervals are diagnostic, not blind confirmation.

The result applies only to Snapshot Serengeti camera-trap presence/count
decisions with text labels. It does not validate audio, video reasoning,
continuous sensor inputs, temporal state, or 95–98% general-purpose Decision
accuracy. A positive joint-task result would justify further data audits, not
an Omni product promotion.
