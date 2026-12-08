# CATER DINOv2 Count Readout Protocol — 2026-12-09

## Purpose and limits

This is a narrow video-only Path A diagnostic: test whether a pinned frozen
DINOv2-S representation supports a supplied-option Decision about an object
count, and whether a small temporal readout or a separate future-latent loss
helps on the same video-grouped split. It is not evidence of real-world video,
audio, image, text, synchronized multimodal reasoning, or product quality.

The CATER-derived count label is a direct property of the segmentation masks.
The earlier binary motion-window label was rejected because its positive rate
varied strongly with temporal window position. The previous mask/position
mismatch report was caused by the wrong channel offset and is withdrawn. The
corrected full-TRAIN scan found zero non-finite XYZ among visible foreground
mask/frame slots. See the [data audit](R2_CATER_MASKED_TEMPORAL_DATA_AUDIT_20261209.md)
and [motion-label support gate](R2_CATER_MOTION_LABEL_SUPPORT_20261209.md).

## Frozen task and data contract

- Source: pinned `google-deepmind/multi_object_datasets` TRAIN objects at
  `a32c3bcbb4c75cb7243894d45fb6f226cd906f65`; do not access official TEST.
- Rights: the original CATER README states Apache-2.0 and the pinned mirror
  includes CATER-with-masks. The exact payload grant remains an evidence-based
  inference, not a separate payload-specific license record.
- One example per exact rendered-video SHA-256. A content-hash split groups
  each full video; it is not a canonical publisher scene ID.
- Shards 0, 50, and 99 are train-only because their frame-24 label support was
  inspected before this extraction. Remaining videos use the fixed
  seed-17 SHA-256 80/20 split. No example is duplicated across splits.
- Decision question: `How many distinct foreground objects will be visible at
  frame 24?`; choices are the fixed integers 0 through 10.
- Target: number of mask channels 1–10 with at least one visible pixel at
  frame 24. Channel 0 is background and excluded.
- Pinned encoder: `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`,
  22,056,576 parameters, frozen; output is one CLS feature per frame.
- Features are extracted for frames 17–24. For every Decision readout, only
  frames 17–23 are inputs. Frame 24's feature is held out as the future target
  for the auxiliary-loss arm, preventing target-frame feature leakage.
- No raw media is persisted. Train, validation and sealed audit remain
  distinct; no sealed audit is loaded. The derived validation is a development
  split, not a blind audit. Project-corpus overlap must be checked before any
  fit.
- The current repository corpus manifests do not list an earlier CATER source;
  this does not prove pixel/content disjointness from every legacy external
  cache. That remaining cross-corpus limitation must be reported.

## Predeclared comparisons

All arms use identical train/validation IDs, seed 17, AdamW (`lr=1e-3`,
`weight_decay=1e-4`), batch size 512, at most 200 epochs, and validation-NLL
best selection with `min_delta=1e-5` and patience 20. Both selected and final
weights are retained. No checkpoint or hyperparameter is selected using any
sealed audit result.

1. `last`: linear 11-option readout from frame 23's frozen feature.
2. `mean`: linear readout from the mean of frames 17–23.
3. `lstm`: one-layer hidden-size-128 LSTM over frames 17–23, then the Decision
   head.
4. `lstm_future`: the same shared LSTM and Decision head, plus a 384D head
   predicting the frozen DINOv2 frame-24 feature. Use cosine distance with
   weight 1.0 alongside Decision cross-entropy with weight 1.0. Record
   Decision-vs-auxiliary gradient cosine on the first eight fixed-order
   training batches. Log train time, validation time, and peak CUDA allocation.
5. A fixed equal-probability ensemble of the validation-NLL-selected `lstm`
   and `lstm_future` heads. This does not tune ensemble weights.

Do not add cross-attention or modality branches to this experiment: the dataset
has one video input stream and one reliable semantic Decision target. Separate
speech, drawing, action, or sensor losses would be unsupported labels here.

## Reporting and decision rule

Record class support and, for each arm, Accuracy, macro recall over classes
present in validation, NLL, multiclass Brier, 15-bin ECE, mean confidence, and
count MAE; include per-class support and accuracy. Retain every validation
prediction with its video hash, target, predicted option, and full probability
vector. Report train CE/Accuracy curves as training diagnostics, not as a
fixed-example generalization gap. Compare arms on the exact paired validation
video IDs with 10,000 paired video-bootstrap replicates and seed 17,001 for
Accuracy and NLL differences. The selected checkpoints and comparisons use
this same validation set, so bootstrap intervals are selection-exposed
diagnostics, not confirmatory or blind-audit uncertainty. Compare the fixed
ensemble to the best single arm by validation NLL and label that comparison as
selection-conditioned.

The completed label audit found 31,752 train and 7,612 validation videos.
Validation labels are 4–10, with at least 113 videos for every observed label;
all of those labels also occur in train. The fixed output still contains all
11 choices, 0–10. Options 0–2 have no training support, and option 3 has one
training example but no validation examples. Retain and report these gaps;
make no quality claim for options 0–3. Do not remove validation examples or
shrink the choice set. The sample-size gate is at least 20 validation videos
for each validation-present label, fixed before model fitting.

The repository's existing corpus manifests do not list a prior CATER source;
exact image-content overlap with every legacy external cache is not available
to verify. Proceed only as a development-validation diagnostic and retain this
limitation. Do not load a sealed audit. If the static `last` readout matches or
beats the temporal arms, conclude only that this task/split does not show a
temporal readout benefit. If the auxiliary arm improves the Decision metrics,
report that as task-specific evidence; it does not establish multimodal
functional specialization or closed-loop cognition.

## Current status

### Attempt 01 and extended-budget follow-up

Attempt 01 completed on 2026-12-09. Both linear readouts reached their 200-epoch
cap while training CE and validation NLL were still decreasing. The two LSTM
arms reached their best validation NLL at epoch 64 and were stopped at epoch 84
by the predeclared patience rule while training CE continued to fall. The
auxiliary future-latent arm's paired validation improvement over Decision-only
LSTM was uncertain. This pattern leaves a possible late-learning/grokking
question open; it is not evidence of a plateau.

Attempt 02 is predeclared to use the same source features, train/validation
IDs, seed 17, model definitions, optimizer, learning rate, batch size, and loss
weights. The only intentional change is the training budget and stop policy:
`max_epochs=1000`, `patience_epochs=1000` (no performance early stop within
the planned budget). Each arm starts from a fresh random readout; Attempt 02 is
not an optimizer resume. Continue saving best validation-NLL and final
checkpoints separately, and evaluate the same validation set every epoch.
This follow-up tests whether later improvement occurs and will remain
validation-exposed development evidence.

The frozen feature extraction completed successfully: all 100 pinned TRAIN
shards and 39,364 videos were processed. Readout attempts 01 and 02 completed;
see [results](R2_CATER_DINOV2_COUNT_READOUT_RESULTS_20261209.md). The official
TEST payload and sealed audit remain unopened.
