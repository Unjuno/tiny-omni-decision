# AVA speech/action multi-output source screen — 2026-12-08

## Decision

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. AVA is a close task-shape match for a
shared audiovisual representation with separate speech-state and visual-action
losses. The public materials do not establish cross-version video alignment or
rights to the original movie/YouTube media, and the available video-group
counts are below the roadmap's provisional independent-validation floor. Do
not fit or acquire media from this source for the current product objective.

## Pinned primary evidence

- Google's [AVA project page](https://research.google.com/ava/) describes
  human-annotated audiovisual activity data, 80 visual atomic-action classes,
  AVA Speech, and Active Speaker labels.
- Google's [official download page](https://sites.research.google/gr/ava/download/)
  states that AVA Actions v2.2 contains 430 videos split into 235 train, 64
  validation, and 131 test videos. Each video is annotated over 15 minutes at
  one-second intervals. Action records include a video ID, timestamp, person
  box, action ID, and within-video person ID; multiple actions can occur for a
  person.
- The same download page describes AVA Speech v1.0 as four speech/noise states
  labeled over 15-minute intervals for 160 videos from an original list of 188.
  AVA Active Speaker v1.0 uses those AVA v1.0 videos and labels speaking state
  for visible faces.
- The page says the listed datasets are made available under CC BY 4.0. The
  reviewed page does not identify a separate license or authorization for each
  underlying movie/YouTube video. The annotation license is not treated here as
  proof of rights to those source media.

## Fit to the proposed architecture

The labels could support distinct objectives on aligned observations:

- Video action head: multi-label/person-localized visual actions.
- Audio speech head: interval classification among no speech, clean speech,
  speech with music, and speech with noise.
- Optional visible-speaker head: per-face speech activity.

This would test branch-specific losses and shared representation gradients.
It would not by itself test output-to-input feedback, sensor inputs, or a
supplied-option Decision benchmark. The action and speech labels belong to
different AVA versions; common video IDs, timestamp alignment, and compatible
train/validation membership were not verified. The 64-video AVA Actions v2.2
validation split is below the provisional 200 independent-group floor. The
speech release has 160 videos total, so it cannot supply 200 validation video
groups. The source materials do not establish that movie/video IDs are
independent of people, production, or source domain.

## Access boundary

This was a metadata-only screen of Google's public project and download pages
and the cited paper. No label files, video/audio media, pretrained checkpoint,
validation/test labels, or sealed audit were accessed or downloaded. No model,
GPU, training, or evaluation was run. No user data or external access request
was submitted.

## Gate to reconsider

Reconsider only if source-media rights and access are established, train-only
annotation files allow a reproducible cross-version ID/timestamp reconciliation,
and a new group-safe design supplies adequate independent validation groups.
Freeze an option/target contract and unimodal, joint, shuffled, and missing-input
controls before fitting. Until then, the existing RoboCasa multi-loss probe is
the only narrow measured evidence for separate losses on a shared latent; it is
not audiovisual product evidence.
