# MAVD audio/video Decision task support — 2026-12-01

## Status

`DEVELOPMENT_PILOT_SUPPORTED; NOT_BLIND; NO_MODEL_FIT_YET`. The MAVD-only
Urbansas annotations support a narrow supplied-option Decision task: for each
10-second clip and candidate vehicle class, predict whether that class is
annotated in both audio and visible video. The label is an exact conjunction
of the independently provided class-presence annotations. It does not claim
the audio and video annotations refer to the same physical vehicle instance.

This source is useful for a bounded audio/video fusion experiment, not for a
general Omni quality claim. All MAVD annotation rows in the Urbansas archive
were read to construct the development corpus. Their overlap with the original
MAVD test partition is unknown, so the corpus is not sealed and no result from
it can be called blind. The original MAVD `annotations_test.zip` was not
downloaded. TAU media was not downloaded or used; only rows marked `MAVD` were
selected for examples. The full annotation CSV parser transiently parsed rows
from the combined archive before filtering them out.

## Source integrity and task construction

The pinned Urbansas Zenodo record is `10.5281/zenodo.6658386`, version 1.0.
The record licenses annotations under CC BY 4.0 and states the MAVD media
subset is CC BY 4.0; TAU media has noncommercial terms. The annotation archive
SHA-256 is
`5d1266f040f0ed9379e2396ad185128007b4a178e000d54df1ef8fd427034c50`.
The MAVD-only video and audio annotation CSV hashes are recorded in the
generated manifest. Each video clip ID maps to matching audio intervals.

Each source clip yields four binary questions with fixed options `no` and
`yes`: “Is a [car/bus/motorbike/truck] event present in both synchronized
audio and video for this 10-second clip?” `yes` is true only when the class is
present in audio labels and in a visible video box (`visibility = 1`).
`offscreen` and empty-scene labels are not vehicle candidates. The target is
derived without inspecting pixels or waveforms. The AV target inherently uses
both annotation sources; the model still must be tested against audio-only,
video-only, and input-perturbation controls because correlations can make one
modality a shortcut.

The builder creates 2,160 candidate decisions from 540 10-second clips. It
maps source date IDs to physical recording sites using MAVD coordinates, so
the two Rivera date IDs are kept in one group. There are only four physical
sites; leave-one-site-out folds are deterministic and keep all clips from a
site together. This gives a development cross-validation structure but only
four independent groups.

| Candidate class | Both-present | Total | Positive rate |
|---|---:|---:|---:|
| Car | 350 | 540 | 64.8% |
| Bus | 96 | 540 | 17.8% |
| Motorbike | 60 | 540 | 11.1% |
| Truck | 18 | 540 | 3.3% |

The truck target is especially sparse. Report per-class Accuracy, NLL, Brier,
ECE, positive recall, and balanced Accuracy; sample-weighted Accuracy alone
would hide the rare-class failure mode. Report each held-out site's results
and the four-site macro average. Do not describe the cross-validation as a
sealed audit or infer broad audiovisual reasoning from it.

## Reproducible task artifact

The tested builder is
`scripts/pretrained_reuse/build_mavd_av_decision_task.py`. Its output at
`C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-decision-task-20261201-attempt-02\`
contains `decision-examples.jsonl` and `summary.json`. The sample JSONL
SHA-256 is
`818bf4acc39695e23e4e7c3b27afcf8ee5809e220830b8f59e5e323e7d171a8b`.
The summary records the four site folds and hashes of their sample-ID lists.
The raw AV media, model checkpoints, and all held-out labels remain outside
Git.

The builder tests verify the Boolean intersection target, filtering of
non-MAVD examples, grouping of the two Rivera date IDs at the same coordinates,
and leave-one-site-out coverage. Targeted result: 3 tests passed; Ruff passed.

## Next experiment gate

Proceed only as a narrow development pilot after the frozen encoder runtime
and media extraction pass. Use pinned, rights-audited pretrained audio/video
representations, keep encoders frozen, and compare audio-only, video-only,
joint single-loss, and joint audio/video-auxiliary-loss branches with one
predeclared configuration and seed 17. Evaluate all four site-held-out folds
once, with no checkpoint selection on those held-out scores. Record input
shuffles/ablations, class-calibrated metrics, trainable parameters, latency,
and VRAM. This experiment can test fusion and auxiliary-loss utility on one
narrow task; it cannot close R2's broader data-quality or blind-audit gates.

## Pinned sources

- [Urbansas labeled set](https://zenodo.org/records/6658386), version 1.0,
  annotation license CC BY 4.0.
- [MAVD-traffic original record](https://zenodo.org/records/4741232),
  version 0.1.0, CC BY 4.0.
