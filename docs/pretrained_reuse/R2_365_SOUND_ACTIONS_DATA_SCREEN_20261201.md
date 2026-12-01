# 365 Sound Actions data-quality screen — 2026-12-01

## Disposition

**Do not admit this source for a product-directed multimodal fit or quality
claim.** It is a useful rights-clear, low-volume source lead for future
training-only audio/video representation probes, but the current record does
not provide enough independent people or an untouched group-disjoint test to
support a credible general Decision evaluation. No dataset archive, labels,
audio, video, model, or sealed data were downloaded or opened for this screen.

## Pinned source and license

- Source: University of Oslo fourMs Lab, Zenodo record v2,
  [DOI 10.5281/zenodo.23971067](https://zenodo.org/records/23971067).
- Official record API: `https://zenodo.org/api/records/23971067`.
- Record ID `23971067`, version `2`, created `2026-11-05T06:44:26.821282+00:00`.
- License in the record metadata: CC BY 4.0. The publisher record says the
  release contains matched WAV, MP4-with-audio and still-image files and
  human annotations. The screen relies on this record-level license assertion;
  it does not substitute for a legal opinion.
- API response: 17,425 bytes, SHA-256
  `f34e31f597f0029a8c6326282b2bc75ec59083b0086c1d603ca279accfb4f4e9`.
- The smallest task-relevant archive is `sound-actions-labels.zip` (58,315
  bytes; publisher MD5 `b60d7f2e82e3791dc23880841ba3dfef`). The video archive is
  1,877,548,445 bytes and the audio archive 325,905,634 bytes. Only metadata
  endpoints were read; these payloads were not acquired.

## What the labels can support

Each of 365 recorded sound-producing actions has three independent raters.
The publisher's v2 README says single-label consensus uses majority vote,
with no-majority cases marked `unknown`; v2 also restores the frame timing
changed in v1 and documents 39 corrected consensus cells. The perception-type
target has 126 `impulsive`, 125 `iterative`, 83 `sustained`, and 31 `unknown`
examples. Only 158/365 examples had unanimous agreement; 176 had 2/3 agreement;
31 had three different judgments. The reported free-marginal multi-rater
kappa is 0.46 across the four outcomes (including `unknown`). Those facts make
the rater-level labels valuable for measuring ambiguity, but they do not
support a 95–98% accuracy expectation without a carefully defined target and
uncertainty-aware scoring.

The source describes one recording per day made by the same recordist across
2022. It contains 365 short recordings (median 6 s; total 56.3 minutes), and
some recordings contain several sequential operations rather than one atomic
event. The record does not provide a train/validation/test split, diverse
recordists, or a certified independent scene/object grouping. Randomly
splitting recordings would risk learning the single recording setup, recurring
objects, or repeated action patterns. A date split alone would not establish
independence.

The perception-type label concerns auditory sound shape, so audio-only may
solve it. The synchronized video could help with object/material/action
questions, but that would require a separate target-definition and input
necessity audit. The record alone does not establish that the same choice
requires both audio and video. This is therefore not yet an admitted joint AV
Decision task.

## Gate assessment

| Gate | Finding | Status |
|---|---|---|
| Pinned publisher source | Immutable Zenodo v2 record and API identity captured | Pass for source pin |
| Dataset license | Publisher declares CC BY 4.0 | Pass for source screen |
| Human target provenance | Three independent raters; v2 majority/correction procedure documented | Partial; moderate agreement and ambiguity remain |
| Synchronized modalities | Matching WAV / MP4-with-audio / still filenames are documented | Partial; no media decode or synchronization check performed |
| Independent generalization groups | One recordist, 365 episodes, no supplied split or certified object/scene group | Fail for current evaluation use |
| Both-input necessity | Not demonstrated; perception type is explicitly auditory | Fail for joint AV admission |
| Scale for the project target | 365 recordings / 56.3 minutes | Fail for broad four-modality quality claim |
| Payload acquisition | None; label archive is 58 KB, media total is about 2.2 GB | Not performed |

## Next justified use

Do not fit on this source now. If used later as a narrow representation smoke,
pre-register a training-only target and a group construction based on the
publisher's object/action/material annotations, inspect all three rater files
without discarding difficult items, and compare audio-only, video-only and
joint controls. Keep the entire source out of blind evaluation because a fresh
participant cohort is unavailable. Prefer a larger rights-clear dataset with
multiple independent recordists and externally defined group splits for the
actual R2-M evidence gate.

## Sources

- [Official Zenodo v2 record and README](https://zenodo.org/records/23971067)
- [Official Zenodo API record](https://zenodo.org/api/records/23971067)
- [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
