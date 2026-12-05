# ADL audio/vibration source audit — interim, 2026-12-02

## Status

`DUPLICATE_PARTIAL_AUDIT_SUPERSEDED_BY_FULL_RECONCILIATION`.

The 2026-12-01 [full-source reconciliation](R2_ADL_FULL_SOURCE_RECONCILIATION_20261201.md)
already verified all 25 source archives and established that the source is
not admitted for model-quality work. This report records a redundant second
acquisition attempt that was stopped after 16/25 files; its artifacts remain
outside Git and were not deleted. The partial audit confirms no new source
data or independent participants, and is superseded for source coverage and
quality decisions by the full reconciliation. No model was fitted or
evaluated, no sealed data was accessed, and no GPU was used.

## Source and rights

- Zenodo record `7937591`, version `1.0`, DOI
  [`10.5281/zenodo.7937591`](https://doi.org/10.5281/zenodo.7937591).
- The pinned record metadata declares `CC-BY-4.0`; attribution is required.
- The paper describes 8,615 labeled activity instances from 14 healthy
  volunteers, recorded in supervised sessions with five fixed multisensor
  devices in one kitchen/dining-room environment. Audio is 16 kHz; vibration
  is approximately 1.085 kHz with per-record sample rates. Audio has no native
  timestamps; the publisher synchronized it to vibration using
  cross-correlation. The paper reports that video was used only for observer
  verification and was not released.
- The participants were 13 men and one woman. The publisher identifies
  participant ID `999` as the `No activity` background recordings, where no
  participant was present. This ID is not a human subject group.
- The official README gives an underscore in the example filename, while the
  actual ZIP central directory and bundled reader use `multisensor-1.hdf5`.
  The implementation matches the actual archive; the README example is a
  documentation inconsistency.

Primary source: [publisher's data descriptor](https://www.mdpi.com/2306-7490/9/12/144).

## Verified payload and actual metadata

The redundant external audit attempt is
`D:\CodexArtifacts\pretrained-reuse-r2-local\adl-audio-vibration-source-audit-20261202-attempt-01`.
Media archives, the pinned Zenodo record JSON, and per-transfer MD5/SHA-256
history remain outside Git. The aggregate metadata audit is committed as the
[partial machine-readable receipt](../../manifests/pretrained_reuse/adl-audio-vibration-source-audit-20261202-partial.json).
The already-existing full acquisition and reconciliation are canonical. The
second attempt reached 16/25 files (3,607,176,942 compressed bytes) before it
was stopped. Its partial machine audit contains 5,058 instances: 231 `No
activity` windows plus 4,827 action instances across 15 classes. This is a
subset of the same pinned source, not additional training coverage. At this
point in the redundant attempt:

- 16/25 ZIP archives are verified; total verified compressed bytes:
  `3,607,176,942`.
- The partial machine audit contains 5,058 activity instances: 231 `No
  activity` windows plus 4,827 labeled action instances in 15 action
  classes.
- Every inspected archive contains five HDF5 files. Across all five devices,
  row count, participant order and trial order agree exactly. Maximum observed
  device timestamp offset is approximately 0.301 seconds. The same trial is
  therefore five sensor observations of one activity instance, not five
  independent examples.
- Per-class support is uneven. The 15 observed human activity classes have
  7–11 participants each, but `Typing` and `Vacuum cleaning` have only 14
  trial groups each, `Sweep` nine, and `Make coffee` 72:

  | Class | Trial groups | Human participants |
  |---|---:|---:|
  | Walk | 464 | 11 |
  | Walk to room | 373 | 9 |
  | Open door | 448 | 11 |
  | Close door | 454 | 11 |
  | Open window | 465 | 11 |
  | Close window | 465 | 11 |
  | Sit down | 466 | 11 |
  | Stand up | 460 | 11 |
  | Light on | 384 | 9 |
  | Light off | 369 | 9 |
  | Typing | 14 | 9 |
  | Make coffee | 72 | 9 |
  | Place plate | 370 | 9 |
  | Sweep | 9 | 7 |
  | Vacuum cleaning | 14 | 8 |

  The observed participants collectively number 14. `Typing`, `Vacuum
  cleaning`, `Make coffee`, and `Sweep` have too few trials for reliable
  participant-held-out estimates as part of a 25-way target. IDs 1, 8, and 17
  appear in at most seven of these 15 classes. Split and uncertainty units
  must be participant and trial, never row or device.
- `Stand up` contributes 460 trials from 11 participants. Five-device row and
  trial order agrees; maximum observed device timestamp offset is 0.244 s.
  Its vibration rates vary by device (median range 1080.0–1088.7 Hz). The six
  slow environmental scalar channels are missing in 40/460 trials on every
  device, while audio and vibration are present.
- `Light on` contributes 384 trials from nine participants. Five-device row
  and trial order agrees; maximum observed timestamp offset is 0.342 s.
- `Typing` contributes only 14 trials from nine participants. Five-device
  row and trial order agrees; maximum observed timestamp offset is 0.132 s.
  The 14 trials are not five-folded into 70 independent examples.
- `Make coffee` contributes 72 trials from nine participants. Five-device row
  and trial order agrees; maximum observed timestamp offset is 0.237 s.
- `Place plate` contributes 370 trials from nine participants. Five-device row
  and trial order agrees; maximum observed timestamp offset is 0.245 s.
- `Sweep` contributes nine trials from seven participants. Five-device row
  and trial order agrees; maximum observed timestamp offset is 0.176 s.
- `Vacuum cleaning` contributes 14 trials from eight participants. Five-device
  row and trial order agrees; maximum observed timestamp offset is 0.180 s.
- In the `Walk` class, 40/464 rows lack each of six slow environmental
  readings. The audio and three vibration axes are present. These slow
  environment channels should not be required inputs for an audio/vibration
  pilot; missingness masks must be retained if those channels are later used.
- `No activity` contains 231 60-second records with participant ID 999 and
  widely separated timestamps. It must be treated as a background/time-block
  control, not mixed into a human participant split as though it came from a
  15th participant.

Verified archive hashes are recorded in the external `download-history.jsonl`.
Current partial machine audit (16/25) SHA-256:
`3c7eae45baa0f63ef01a2f2d3dfd98343e0925036d51cceb81b9039140109d4b`.
The 15/25 interim audit had 5,044 rows / 14 action classes, 3,255,775,660
verified archive bytes, and SHA-256
`2f78819368df2517ae92e131174e4520a1597f3195e194f501672391772e9b9e`.
The 14/25 interim audit had 5,035 rows / 13 action classes, 3,128,745,847
verified archive bytes, and SHA-256
`fa17c01da99b3f653f0cef269bb425464aae77255dd7218ea3b6097ca568a409`.
The 13/25 interim audit had 4,665 rows / 12 action classes, 3,043,428,406
verified archive bytes, and SHA-256
`8fea21c38e53bd4da72d4f988741ecb6e2f7d1a954eb8d63383a337fef2d5148`.
The 12/25 interim audit had 4,593 rows / 11 action classes, 2,852,302,543
verified archive bytes, and SHA-256
`2a2df7882a78d2ba78b3d1c525edf66efed5ffd5f22fbca23b1242fffbd573fa`.
The 10/25 interim audit had 4,210 rows / 9 action classes, 2,594,554,888
verified archive bytes, and SHA-256
`86dca10e2eadf9f9dac8c986c63e30979fcb11a867418f54ff5e12ce1f7fa537`.
The 8/25 interim audit had 3,366 rows / 7 action classes, 2,260,134,881
verified archive bytes, and SHA-256
`8cae6a9489603a28e2baaa51dbe0de53d7dff759ff2b8c54d8819b0f2c8090279`.

### Interrupted archive and safe continuation

The initial PowerShell acquisition ended while downloading `14_sweep.zip`
after 70,009,516 bytes with `ResponseEnded`; that `.part` was never treated as
verified. A 1 KiB official Range probe returned HTTP 206 and the expected
`Content-Range` against the pinned 127,029,813-byte file. The new resumable
downloader appended only validated ranges to the existing partial, then
verified the completed archive against the official MD5 before promotion.
Its SHA-256 is
`89eedd1cb62f6117f0a6cb9e01f0f7863d1997dbdf0118b78817c85ac6811fe0`.
The JSONL retains the failed attempt and the later successful receipt; the
audit resolves repeated keys by the latest receipt. Six CPU tests cover range
continuation, bounded retries, ignored/mismatched ranges, interrupted bodies,
and bad checksums. The first `Vacuum cleaning` resume also encountered a
truncated body at byte 134,186,024; the bounded-retry implementation was
tested before the run was resumed again.

## Data-quality implications

This source has only 14 human participant groups and one room layout. The
current 15 action classes cover seven to eleven people each; this is far
below the roadmap's provisional 200-independent-group target for an optional
sensor task. It cannot support a general sensor-quality claim or the
project-wide 95–98% target. A low-power, task-specific exploration would need
to stay explicitly exploratory and use participant-held-out evaluation.

The source has one activity-class label per record. It can support an
audio-only, vibration-only, and joint-input comparison for this narrow activity
classification task. It does not provide independent speech, drawing, motion,
or future-state output labels, so it does not justify adding separate output
branches or their losses. Before any fit, duration-only, device-only, and
recording-order controls are required: the publisher reports large class
duration differences, repeated supervised sessions, and prompted activity
starts. Model inputs must exclude archive names, filenames, trial IDs,
participant IDs, timestamps, and sensor IDs.

The input-fusion hypothesis should only proceed if the completed audit confirms
participant coverage and event alignment, and if modality-ablation results
show that the second input contributes beyond duration, device, and protocol
controls. The evaluation must preserve all activity classes and report macro
and per-class calibrated metrics; no class may be removed to improve Accuracy.

## Reproduction and next gate

The audit code is `scripts/pretrained_reuse/audit_adl_audio_vibration_source.py`.
Its four CPU tests cover five-device row/group integrity, cross-device
timestamp offsets, duplicate groups, and non-finite timestamps. The full source
audit must be run without `--allow-incomplete` after all 25 archives pass
official size/MD5 verification. Raw media and model weights remain outside Git.

The redundant transfer was stopped after discovering the full verified
acquisition in the prior reconciliation. Its remaining `.part` file was
preserved; no attempt was made to complete or delete it. Do not repeat this
acquisition. The prior full reconciliation is the source-of-truth for the
complete class-by-participant inventory and the decision not to fit this
source. Next data work should focus on a different, rights-cleared source with
enough independent groups and labels that require the input modalities.
