# AVPS-360 train-only data preflight — 2026-12-08

## Decision

**Conditional data candidate for a narrow audio-visual source-to-region
Decision task. Not admitted as a general Omni quality benchmark and not yet
used for model fitting.** This preflight validates label coverage and basic
alignment only. It does not measure model quality.

## Pinned source and scope

- AVPS-360: Zenodo record `23400590`, version `2.0`, annotation license `MIT`;
  source record DOI `10.5281/zenodo.22688483`.
- File: `AVPS-360_dev_annotations.json`, 66,607,669 bytes.
- Zenodo-published MD5: `6111d0b81187e795fe70df024d1c1c7d`.
- Downloaded SHA-256:
  `d2e983115998e8258fe9697387f641bdb97beaec99853fd4babf942ea282c8d9`.
- Existing STARSS23 training allowlist:
  `docs/pretrained_reuse/starss23-splits-v1/train.jsonl`, SHA-256
  `571c2b537a809b2f92c9289fd932c20e0169ca1c0e38f4dc0f4c6ad6ef2ac978`.
- The source recording and annotation source must both be cited and their
  licenses retained. No AVPS media is bundled in the annotation file; the
  existing STARSS23 audio/video cache was not read or changed in this audit.
- The source includes additional development recordings. The audit script
  recognizes video metadata, then decodes annotation objects only when their
  `video_id` maps to one of the 49 frozen project training clips. The guarded
  run raw-scanned 217 non-allowlisted annotation objects and decoded zero of
  them. No AVPS evaluation-annotation file was downloaded.

### Exploratory parse disclosure

Before the guarded audit script was written, exploratory schema checks used
Python's standard `json.loads` on the complete development JSON. This parsed
non-allowlisted annotation objects in memory, but no non-allowlisted labels
were aggregated, reported, used to fit a model, or used for checkpoint/model
selection. The development file identifies both `dev-train` and `dev-test`
source groups. Treat the non-allowlisted part as exposed for future work; it
must not be used as a blind validation or audit set. The separate AVPS
evaluation-annotation file remains unopened. The guarded re-run below is the
only result used for the counts in this report.

## Train-only counts

The matched allowlist was exactly 49/49 recordings across six rooms. The
annotation provides 1 Hz frame labels and person instance masks:

| Measurement | Train-only result |
|---|---:|
| Annotated videos | 49 |
| Video frames | 9,926 |
| Frames/video (min / median / max) | 54 / 215 / 389 |
| Person track instances | 123 |
| Recordings with multiple annotated tracks | 45 / 49 |
| Track-frames with a sound event label | 9,050 |
| Track-frames with a visible person mask | 9,035 |
| Sound-labeled track-frames without a mask | 15 |

Class IDs are confirmed from the source README. Counts below are track-frame
labels, so a frame with multiple class labels contributes to each class.

| Sound event | Active track-frames | Frames with exactly one active source of this class | Frames with multiple active sources of this class |
|---|---:|---:|---:|
| Female speech | 4,243 | 3,715 | 264 |
| Male speech | 3,969 | 3,602 | 181 |
| Laughter | 591 | 338 | 115 |
| Footsteps | 298 | 280 | 8 |
| Clapping | 21 | 15 | 3 |

The single-source counts are candidate support counts, not independent
examples: adjacent frames from a recording are correlated. Any future split
must group by recording/room and must not randomly split frames or tracks.

## Data quality and task boundary

- The source labels a visible person only when that person is producing a
  sound. Under occlusion, a sound label can remain while the mask is absent;
  therefore mask absence is not a negative or silence label.
- The annotations do not enumerate all visible silent people. They cannot by
  themselves create valid “active person vs inactive person” distractor
  choices. Candidate sectors/locations must be fixed independently of the
  sound-source masks, and mask-derived answer choices are prohibited.
- Annotation is at 1 Hz. It can support coarse source-region decisions, not
  fine-grained lip synchronization or fast motion claims.
- Speech dominates. Clapping has only 15 single-source frames, so it cannot
  support a robust class-specific result here.
- This is a small, indoor, 360-degree audio-visual source task. It says nothing
  about text, ordinary images, general video reasoning, or broad audio quality.
- A future Decision experiment would need same-recording audio/video
  alignment, fixed choices, modality-shuffle/audio-only/video-only controls,
  room-grouped uncertainty, and an independent clean test source. No such
  experiment was run here.

## Reproduction

The CPU-only audit is implemented in
`scripts/audit_avps360_train_annotations.py`; tests are in
`tests/test_avps360_train_annotations.py`. It ran with the frozen project
training split and the pinned file above. Audit script SHA-256:
`3367e3998f667d99391c2fd95a1b64a671e5c9a94f8fb2041f984b6cb9ce62aa`.
The machine result (SHA-256
`9eb2fa449134e1e712993b76b9a837a809411907760afff7ee863a7ac70be7dc`)
is stored outside Git at:

`C:/CodexArtifacts/pretrained-reuse-r2/avps-360-train-only-preflight-attempt-01/train-only-result.json`

The raw 66.6 MB annotation file and all media remain outside Git. No model was
loaded, no training/evaluation was run, and no GPU, cloud compute, or sealed
audit was used.

## Source references

- [AVPS-360 source record and annotation format](https://zenodo.org/records/22688483)
- [STARSS23 source record](https://zenodo.org/records/7880637)
