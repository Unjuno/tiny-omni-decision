# MotorSense source and data-quality screen — 2026-12-10

## Disposition

`REVIEW_NOT_ADMITTED_FOR_FIT_OR_EVALUATION`. MotorSense is the strongest new
lead found in this screen for a narrow video-plus-sensor multi-output study:
the release pairs egocentric video with bilateral EMG/IMU and supplies action
and hand-contact annotations. It does **not** currently clear the project-use
terms, participant-independent split, or annotation-quality gates. Do not
download annotation contents or media, train, or evaluate against it until
those gates are resolved.

This screen was metadata-only. It accessed the pinned Hub API response, the
dataset card, and the complete paginated file inventory. It did not open any
annotation file, video, EMG/IMU sample, model checkpoint, validation result, or
sealed audit. No GPU or paid compute was used.

## Pinned release inventory

- Hub dataset: `edessa/motorsense`
- Hub revision: `3fec7844694f692a11d2818735aec535a001b7f7`
- Code repository: `edess442/MotorSense`
- Code revision observed: `536180c611834ae81a8dea14716896284057da77`
- The Hub API reports license tag `other`; the pinned tree has no file named
  `LICENSE`, `TERMS`, or `DATA.md`. The paper says the release is subject to
  research-use terms, but those exact terms were not available in the inspected
  Hub card or file inventory. Product-training rights therefore remain
  `UNKNOWN`; public downloadability is not treated as permission.
- The full paginated file inventory contains 2,240 entries / 1,864 files and
  totals 885,215,118,517 bytes (about 885 GB decimal). This agrees with the
  project card's approximate 0.9 TB size claim. The 370 recording folders each
  have a `frames.tar`; there are 1,850 files under those folders. The inventory
  includes 29,136,132 bytes of annotation files and 328,998,282 bytes of
  checkpoints, but their contents were not accessed.
- The Hub card reports 370 recordings, 5,209 verb/noun action segments on 85
  recordings, and 4,700 per-hand contact intervals on 57 recordings. The
  project page reports 10,418 action segments and 9,400 contact intervals,
  apparently using per-hand-expanded counts. These counting conventions must
  be pinned before support claims; the two totals are not interchangeable.

The inventory API is paginated. An initial first-page-only count showed 122
recordings; following all three `Link: rel=next` pages corrected that count to
370. The final count and hashes of all three page bodies are recorded in the
machine manifest. The first-page count must not be cited as a release shortfall.

## Task fit and data risks

The release contains RGB video, two 8-channel EMG streams, bilateral 6-axis
IMU, frame timestamps, hand boxes, verb/noun action segments, and hand-contact
intervals. These could support a *narrow* shared-latent comparison with
separate action and contact losses, plus video-only, sensor-only, and fused
controls. This is a plausible test of the proposed multi-output idea, not
proof that more branches help. Action and contact labels cover only subsets of
the recordings, and no supplied-option probability contract is provided; any
conversion to the product's JSON probability output would need a fixed,
semantics-preserving task definition before data selection.

Data independence is unresolved. The paper identifies eight contributors to
the 37 Aria recordings, but says the 333 smartphone recordings are not
attributed to participants. Recording-level holdout cannot be called
participant-independent when these identities are absent. The paper reports
held-out validation recordings for the action/contact tasks, but the inspected
public material does not establish subject-disjoint downstream validation.
The paper also reports dropping about 4% of candidate training windows because
of EMG gaps, saturation, or artifacts; this is an observed signal-quality
filter, not a label-error estimate.

The paper states that participant videos were screened and face de-identifying
was applied. The Hub dataset card separately warns that frames are not
face-blurred. Treat this privacy-description mismatch as unresolved until the
actual release policy and affected recording subset are clarified. The paper
also describes convenience recruitment and acknowledges that the participant
pool is not population-representative and that EMG fit can exclude slender
forearms.

The card and pinned tree do not list an audio stream. Although the paper
describes audio being enabled for some Aria captures, this release inventory
does not expose audio files, so MotorSense must not be counted as an audio
dataset for this project.

## Admission gates

1. Obtain the exact dataset terms governing model training and intended
   product use; do not infer rights from the Hub's `other` tag, code license,
   paper license, or public access.
2. Resolve the face-blurring/de-identification mismatch before any human-media
   use.
3. Establish a recording/participant map for the smartphone sessions or keep
   them out of any claim requiring participant-held-out generalization.
4. Inspect the pinned split metadata and annotation provenance only after the
   terms permit it; quantify label coverage, class support, annotation review,
   and group overlap for the selected tasks.
5. Define a fixed Decision option contract and compare video-only, EMG/IMU-only,
   fused, missing, and time-shuffled inputs before adding extra heads or
   cross-attention.
6. Resolve the 5,209 vs. 10,418 and 4,700 vs. 9,400 annotation count
   conventions; estimate a bounded subset only after gates 1–3 pass.

## Reproduction

The CPU-only inventory auditor is
[`audit_motorsense_release_metadata.py`](../../scripts/pretrained_reuse/audit_motorsense_release_metadata.py).
It pins the Hub API/card and all pages of the Hub tree, refuses hash or count
mismatches, and stores only aggregate counts. Three offline tests cover
pagination parsing, group accounting, duplicate paths, invalid sizes, and
absence of recording IDs in the summary. Machine-readable result:
[`motorsense-source-data-screen-20261210.json`](../../manifests/pretrained_reuse/motorsense-source-data-screen-20261210.json).
The executed aggregate receipt is outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2-local/motorsense-release-metadata-screen-20261210-attempt-01/result.json`
with SHA-256
`bef00709e7610c31e9e82a5dfbb317176822a1e193432c23188c899145d550c`.

## Primary sources

- [Official MotorSense project page](https://www.cs.umd.edu/~edessale/motorsense/)
- [MotorSense paper and appendix](https://arxiv.org/abs/2610.41127)
- [Pinned MotorSense Hub dataset card](https://huggingface.co/datasets/edessa/motorsense/tree/3fec7844694f692a11d2818735aec535a001b7f7)
- [Pinned Hub release API](https://huggingface.co/api/datasets/edessa/motorsense)
- [Pinned GitHub repository](https://github.com/edess442/MotorSense/tree/536180c611834ae81a8dea14716896284057da77)
