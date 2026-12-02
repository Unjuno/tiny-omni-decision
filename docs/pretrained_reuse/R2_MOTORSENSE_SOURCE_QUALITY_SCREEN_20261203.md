# MotorSense source-quality screen — 2026-12-03

## Decision

REVIEW_NOT_ADMITTED_FOR_PATH_A_FIT. MotorSense is a promising synchronized
video + EMG/IMU action dataset, but its data license is not established by the
pinned source metadata, its full payload exceeds available D: space, and its
released file inventory exposes no audio files. Do not download recordings or
use this source for model fitting until the rights and task fit are resolved.

## Pinned primary-source evidence

- Official project page: https://www.cs.umd.edu/~edessale/motorsense/.
- Dataset repository: https://huggingface.co/datasets/edessa/motorsense.
- Pinned Hub revision: 3fec7844694f692a11d2818735aec535a001b7f7 (last modified
  2026-10-28 21:14:37Z).
- Hub API declares license: other; the pinned dataset README has no explicit
  data-use license terms. The linked GitHub code repository is MIT-licensed,
  which does not license the separate dataset files. No permission request was
  sent and no dataset payload was acquired.
- Hub-reported full repository storage: 883,506,309,985 bytes (about 883.5 GB
  decimal), versus 188.98 GB free on D: at the audit. The full source does not
  fit locally. A metadata-only subset may be smaller, but that does not resolve
  rights.
- Metadata-only payload retained outside Git:
  D:\CodexArtifacts\pretrained-reuse-r2-local\motorsense-source-screen-20261203-attempt-01\.
  Pinned README SHA-256:
  c91d2cd304d6861576bb688f567c84820951857fd278fa3d8df005e099425f2e.
  Compact source receipt SHA-256: $sha.

## Data and task quality signals

The publisher describes 370 egocentric recordings (70.4 hours; 5.97 million
frames) with synchronized bimanual EMG and IMU. The pinned data card lists
5,209 action segments across 85 recordings, 57 verbs and 180 nouns, plus 4,700
hand-contact intervals across 57 recordings. These are useful action/contact
supervision signals for a future sensor-inclusive task, but annotations do not
cover all 370 recordings. The README says smartphone sessions are not attributed
to participants, limiting participant-disjoint grouping for most of the 333
smartphone recordings. It also states faces are not blurred.

The official Hub file inventory contains video frames, EMG/IMU CSVs, poses,
boxes, and annotations, but no audio file paths. The project abstract mentions
audio; the actual pinned Hub payload inventory does not provide it. Therefore
this release cannot serve as the synchronized audio-video source as currently
published.

## Gate disposition

- Data rights for model training: **UNKNOWN / NOT ADMITTED**.
- Independent participant grouping: **PARTIAL / INSUFFICIENT for all recordings**.
- Video + EMG/IMU task fit: **PROMISING but narrow** (action recognition and
  hand-contact supervision, not broad option-based Decision quality).
- Audio availability in pinned release: **NOT PRESENT in Hub file inventory**.
- Full acquisition feasibility on current D: **FAIL** (full repository exceeds
  available space by more than 4×).
- No audio/video payload, labels, or model checkpoint was downloaded or
  evaluated. No GPU or training was used.

Next eligible action would be a publisher clarification of data-training
rights and a license-scoped subset inventory; it does not justify starting a
model experiment now.
