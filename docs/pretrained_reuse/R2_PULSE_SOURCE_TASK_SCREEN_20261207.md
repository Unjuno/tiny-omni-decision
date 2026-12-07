# PULSE source/task screen — 2026-12-07

## Decision

**`RESEARCH_ONLY_NOT_ELIGIBLE_FOR_PRODUCT_FIT_OR_QUALITY_PASS`.** PULSE is a
strong structural match for a narrow sensorimotor time-series study: it has
five synchronized sensor streams, auxiliary first-person video, and temporal
action labels. Its dataset is explicitly CC BY-NC 4.0, however, and the
annotated cohort contains only 36 volunteers. It therefore cannot be used to
train or promote the commercial/product model under the current project goal,
and it fails the project's provisional minimum of 200 independent source
groups even for a quality PASS. Do not acquire or fit this dataset for the
product path.

PULSE may be reconsidered only for a separately scoped noncommercial research
probe after checking the exact license and use restrictions, and only if the
probe answers a concrete question that cannot be answered with an eligible
source. This screen itself did not accept the license on anyone's behalf.

## Pinned source and rights

- Dataset repository: [`velvet-pine-22/PULSE`](https://huggingface.co/datasets/velvet-pine-22/PULSE)
- Dataset revision: `4317a10eb6bb6b5af2b9512660221b1fe6d451cb` (resolved from
  `refs/heads/main` on 2026-12-07).
- Pinned README SHA-256:
  `1c812aee7a69f5fb0564bdd92e37bc2bd89cde218c9ef50bcd7a417d6c6da3d0`.
- Companion code repository:
  [`velvet-pine-22/PULSE-code`](https://huggingface.co/velvet-pine-22/PULSE-code),
  revision `dffbc1ff694d20cd4ccbe0831ef7d76a508fda9c` (`main`, 2026-12-07).
  Its README advertises benchmark code and volunteer-stratified fold files;
  individual fold files were not fetched or independently overlap-audited.
- Dataset card and license identify CC BY-NC 4.0; the gated card also states
  no commercial redeployment, no participant re-identification, and no covert
  worker surveillance or biometric identification without freely given
  consent. These restrictions are additional to the license label.
- The benchmark code license is stated as MIT, but that does not change the
  dataset's noncommercial restriction.

## Data/task fit and quality evidence

The pinned dataset card reports 40 volunteers, 337 recordings (304 task and
33 motion-primitive recordings), about 9.6 hours, 282 recordings with dense
annotations, 7,356 reviewed action segments, and 54 objects. Only 36 volunteers
have dense annotations. Recordings are nested within volunteers; neither the
337 recordings nor 7,356 segments are independent source groups. The effective
annotated group count is at most 36, below the project's 200-group threshold.

Five streams (motion capture, surface EMG, eye tracking, IMU, finger pressure)
are aligned to a nominal 100 Hz timebase. First-person video is auxiliary and
has no audio. The dataset card reports video for 312 recordings, with
scene-camera video for 311; the videos are explicitly outside the T1–T7
benchmark protocol. Thus this source cannot establish audio/video quality or
the product's four-modality target. It could support a narrow sensor-plus-video
temporal task, such as grasp anticipation or cross-modal pressure prediction,
but these are not supplied-option calibrated Decision tasks as released.

The authors report volunteer-stratified five-fold evaluation in the companion
code, but this screen did not fetch fold IDs or verify fold membership. The
legacy `split` field is described as an earlier subject-independent split and
is not the paper protocol. Any future research probe must pin/hash the fold
files and verify group isolation before use.

Label evidence is better than weakly supervised web labels: the release says
action segments were initially generated with a VLM and then checked,
confirmed, or corrected segment by segment by a human reviewer. Independent
reviewer agreement, adjudication across reviewers, and reliability statistics
are not reported in the reviewed card. Labels cover about 73% of annotated
recording time, and segment boundaries have one-second resolution. Rare
classes and heavy imbalance remain material: `support` occurs once,
`stabilize` is about 0.1%, and grasp/move/place account for 59% of segments.
These issues require per-class and per-volunteer metrics; row-level accuracy
alone would be misleading.

Sensor availability is systematically uneven. Only 198 of 304 task recordings
are reported to contain all five streams; early volunteers have intermittent
motion-capture and pressure coverage. Thirty-six annotated recordings lack
motion capture, while v14 lacks both motion capture and pressure. A complete-
case experiment would therefore select a smaller, nonrandom subset and must
report its volunteer composition. The release also documents recording/video
exceptions and varying sensor schemas.

## Storage and acquisition boundary

The card estimates roughly 10 GB for the sensor/annotation bundle, about 12 GB
for raw motion-capture skeleton data, and about 63 GB for released videos. No
payload, annotation rows, split IDs, media, features, or checkpoints were
downloaded or opened for this screen. No model was loaded; no GPU, training, or
evaluation was used; no sealed audit was accessed. Storage fit is not a reason
to acquire a dataset that is not eligible for product use.

## Reconsideration gate

1. Keep PULSE out of product training and quality claims while CC BY-NC 4.0
   applies.
2. If an explicitly noncommercial research probe is separately authorized,
   first pin and hash exact license text, dataset card, fold files, and code;
   audit participant-group folds, split overlaps, stream availability, and
   object/scenario distributions without opening a sealed audit.
3. Define one narrow temporal task and a frozen group-level evaluation. Compare
   sensor-only, video-only, joint, missing-stream, shuffled-stream, and
   time-offset controls. Treat the released labels as human-reviewed but not
   independently adjudicated; report class support, coverage, and uncertainty.
4. Do not use the 36 annotated volunteers to claim the project's 200-group
   quality gate or broad product generalization.

## References

- [Pinned PULSE dataset README](https://huggingface.co/datasets/velvet-pine-22/PULSE/blob/4317a10eb6bb6b5af2b9512660221b1fe6d451cb/README.md)
- [PULSE dataset project page](https://scut-hai.github.io/PULSE/)
- [Pinned companion-code repository](https://huggingface.co/velvet-pine-22/PULSE-code/tree/dffbc1ff694d20cd4ccbe0831ef7d76a508fda9c)
- [PULSE paper preprint](https://arxiv.org/abs/2611.39720)
