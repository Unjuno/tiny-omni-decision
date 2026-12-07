# 365 Sound Actions source/task screen — 2026-12-07

## Decision

**`EXPLORATORY_ONLY_NOT_ELIGIBLE_FOR_QUALITY_PASS`.** This is a rare
rights-clear, synchronized audio/video source with three independent human
ratings and an explicit correction history. It is well matched to a narrow
audio-visual sound-event Decision probe. However, all 365 recordings were made
by one recordist, there is no official train/validation/test split, and 31
items have no majority for the 3-way sound-shape target. It cannot support a
generalization or product-quality pass under the project's minimum of 1,000
examples and 200 independent groups.

The source may be reconsidered for a clearly labeled, low-power exploratory
diagnostic only if a concrete question about visual contribution to sound
shape is useful. It is not broad audio understanding, speech, video reasoning,
sensor fusion, or evidence for the four-modality model.

## Pinned release and rights

- Zenodo record `23971067`, DOI `10.5281/zenodo.23971067`, version 2, published
  2026-11-05 by the University of Oslo fourMs Lab.
- Publisher license: CC BY 4.0. The videos are recordings created by the
  dataset's named recordist, rather than a scrape of unrelated source-video
  assets.
- Version 2 preserves phone video timing at 60 fps for 357 files; seven files
  average 59/61 fps and file 030 remains 25 fps due to a damaged camera take.
  Version 1 resampled videos to 25 fps. Pin v2 if any later exploratory work is
  approved.
- The publisher provides `SHA256SUMS.txt` and `self_check.py`; payload hashes
  were not fetched or verified in this metadata-only screen.

## Label quality and task shape

The release contains 365 audio/video recordings of sound-producing actions
recorded once per day through 2022. Three raters independently labeled each
sound as impulsive, sustained, or iterative. The release reports consensus
counts of 126 impulsive, 125 iterative, 83 sustained, and 31 with no majority.
The 31 uncertain cases must remain explicit; do not force them into a class or
hide them when reporting coverage.

Version 2 corrects 39 consensus cells across 35 items from earlier copies of
the master/combined labels. It publishes the three rater files, the correction
table, and a script reproducing the corrected consensus from the unchanged
individual ratings. Any future use must derive consensus from the three rater
files and the v2 correction rule, rather than reuse stale copies or treat the
consensus as error-free.

The source is not a set of 365 independent human actors: one person recorded
all actions and the same three raters labeled all items. Repeated objects,
settings, action families, and recording days may create further dependence;
those identities have not been audited. Each file may also contain several
operations, and the publisher explicitly warns that treating every file as
one atomic event can be wrong. A temporal model must therefore be evaluated
against a task definition aligned to the full sequence, not an assumed single
action label.

A derived fixed-option task could ask which of the three sound-shape labels
best matches the audio/video. That is a project-created target protocol, not
an official calibrated option-probability benchmark. For any exploratory
readout, compare audio-only, video-only, joint, audio-shuffled, video-shuffled,
and majority/label-prior controls on identical clips. Use the rater vote
distribution or a predeclared uncertainty rule, and report the 31 no-majority
items separately. A single recordist limits the claim to this creator's
recording style even if clips are grouped by action or object.

## Storage and access boundary

The publisher lists 325.9 MB of audio, 1.9 GB of video, 84.4 MB of stills,
58.3 kB of label archive, and small metadata/checksum files. No files were
downloaded or opened. No specific labels, item identities, media, feature
archives, or pretrained models were accessed. No model was loaded, no GPU was
used, no training/evaluation ran, and no sealed audit was accessed.

## Reconsideration gate

1. Do not use for a quality PASS: 365 clips fail the 1,000-example floor;
   independent action/object/day group counts are unverified, and a single
   recordist cannot support recordist-held-out generalization.
2. If the narrow exploratory question is worthwhile, pin and hash the complete
   v2 release, verify every media/label checksum, and reconcile video/audio
   stems one-to-one before feature extraction.
3. Derive the target from the three independent rater files and v2 correction
   script; report vote agreement, abstentions, class support, and all 31
   no-majority examples.
4. Freeze a clip-level split before fitting, with action/object/day clusters
   audited from training metadata. State plainly that the sole recordist
   remains common to all splits and that the resulting evidence is
   single-recordist exploratory evidence.
5. Keep 95–98% product aspiration and the 1,000-example/200-group threshold
   unchanged. Do not add fusion/gating complexity unless joint input improves
   a predeclared proper score over matched single-modality controls.

## Follow-up acquisition decision — 2026-12-07

A bounded transfer was started to check whether a small synchronized-media
probe could concretely support separate output objectives. It was stopped
before decoding any media when the source/task audit showed that it has only
one shared three-class sound-shape target for audio and video. It has no
separate speech, action, or future-prediction targets, so it cannot test the
proposed distinct-output-loss hypothesis. The one-recordist and small-group
limitations also remain.

The assistant-started transfer was stopped after 159,383,552 bytes of the
325,905,634-byte audio archive had been written. That partial file was
preserved outside Git at
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\sound-actions-av-path-a-20261207-attempt-01\\source\\sound-actions-audio.zip`;
its SHA-256 is
`6a776e7441a95e97cbb8324f185586edeadb6be412fbc87c3250c49163cd7596`. The
publisher checksum was not verified, the video archive was not started, and
no media was extracted, decoded, or viewed. A machine-readable stop record is
at `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\sound-actions-av-path-a-20261207-attempt-01\\acquisition-stop-record.json`.

No model, GPU, training run, existing corpus, checkpoint, or legacy worktree
was changed. Do not resume this partial transfer for the multi-output study;
reconsider the source only for the separate, low-power audio/video sound-shape
question described above.

## References

- [Zenodo v2 record and README](https://zenodo.org/records/23971067)
- [Version 1 record](https://zenodo.org/records/23962608)
- [Guo, Tørresen & Jensenius, 2026, dataset paper](https://doi.org/10.5334/tismir.223)
