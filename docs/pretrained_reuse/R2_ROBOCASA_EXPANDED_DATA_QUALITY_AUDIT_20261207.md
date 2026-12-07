# Expanded RoboCasa multi-task data audit — 2026-12-07

## Finding

`PASS_METADATA_AND_METRIC_RECONCILIATION_WITH_TASK_CONTRACT_WARNINGS`. The
existing four-family RoboCasa experiment is substantially more diverse than
the SteamInMicrowave probe: 814 episodes from 695 raw scene groups, with 548
fit-train and 137 fit-validation groups. Pinned split metadata reports zero
cross-split scene-group overlap and zero cross-split exact media duplicates.
This is useful task diversity, but it is still a simulated household domain,
not a broad natural-world Omni Decision battery.

The source is `robocasa/robocasa` at
`e1e5355827e76b937255d252d053017e9a225bbd`, with CC BY 4.0 dataset terms per
its pinned README. Its four high-level families contain 814 episodes:

| Family | Episodes | Task-description IDs | Fit-validation examples |
|---|---:|---:|---:|
| CloseBlenderLid | 106 | 1 | 325 |
| LoadDishwasher | 100 | 1 | 845 |
| NavigateKitchen | 503 | 13 | 499 |
| StirVegetables | 105 | 69 | 1,332 |

These are four task families; task-description IDs are family-local labels,
not independent task domains. The feature cache represents 12,847 windows,
15,256 unique RGB frames, and 102 instruction strings. The visual encoder is
frozen DINOv2-small (22,056,576 parameters); the
instruction encoder is frozen MiniLM-L3 (17,389,824 parameters); zero encoder
parameters were trained. Video, proprioception, and instruction features were
used, with no audio input.

## Data and task-contract defects

The fit's action-option semantic audit discretized action-vector dimension 6
as `[negative_y, neutral_y, positive_y]`. That target is degenerate for
NavigateKitchen: all **1,698/1,698** train action rows are neutral, so the
majority baseline is 100% without reading any input. The same class definition
is not a valid comparable Decision target across all four families. The full
continuous-action model result must not be reinterpreted as option-choice
accuracy.

Several model targets also have unequal coverage. The fit used stage labels on
7,006/9,846 train windows and 2,177/3,001 validation windows; future-video
targets were present for 9,212/9,846 train and 2,832/3,001 validation windows.
This missing-label structure affects which heads contribute to each batch and
must remain visible in any multi-output comparison.

## Existing measured comparison, reconciled from saved predictions

The experiment used frozen DINOv2/MiniLM features and validation-selected
readouts. It is existing development evidence; this audit did not refit or
rescore the models.

| Readout | Selected epoch | Macro-task action normalized MAE | Other outputs |
|---|---:|---:|---|
| Cross-attention, action only | 20 | 0.3189 | — |
| Cross-attention, action + state + video + stage losses | 31 | 0.3249 | Stage Accuracy 88.10%, ECE-15 0.102; future-video macro-task normalized MSE 0.6125 |
| Late-fusion, four losses | 19 | 0.3478 | Stage Accuracy 87.87%, ECE-15 0.101; future-video macro-task normalized MSE 0.6316 |

### Saved 50:50 multi-output ensemble

A separate fixed ensemble of the two existing multi-output readouts was
reconciled from its saved predictions. The ensemble averages action,
future-state, and stage outputs; it does not average the future-video target.
All comparisons use the same already-exposed 3,001 validation windows / 137
scene groups. There was no refit, model reload, checkpoint selection, or new
inference.

| Readout | Macro action normalized MAE ↓ | Macro future-state normalized MAE ↓ | Stage Accuracy ↑ | Stage NLL ↓ | Stage Brier ↓ | Stage ECE-15 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Cross-attention multi-output | 0.3249 | 0.1932 | 0.8810 | 0.7873 | 0.2155 | 0.1019 |
| Late-fusion multi-output | 0.3478 | 0.2428 | 0.8787 | 0.7659 | 0.2216 | 0.1006 |
| Fixed 50:50 ensemble | **0.3210** | 0.1964 | **0.8865** | **0.5946** | **0.1924** | **0.0724** |

Paired scene-group bootstrap over 10,000 resamples (seed 17) puts ensemble
minus cross-attention action MAE at −0.00385 (95% percentile interval
−0.00639 to −0.00138), and ensemble minus late-fusion at −0.02675
(−0.02941 to −0.02412). These are exploratory intervals on validation that
selected the checkpoints. The ensemble still does not beat the matched
action-only control (0.3189 MAE). Its stage calibration improves on this
cohort, but stage labels exist for only 2 of the 4 task families (2,177 of
3,001 rows) and are simulator-derived. The ensemble therefore does not show
that separate losses improve the main action Decision or that the heads
generalize. It also combines two readouts, so it costs more runtime/parameters
than either alone.

The result JSON SHA-256 is
`7c37b0541d37f741b074199ab3b2d42e63384e3594817658039935d921dc8133`; the saved
ensemble-prediction SHA-256 is
`af2af3035a404a29a66101251595d9137613140bdd3a9f6a0ebe73e83066c7aa`. The
result records the frozen validation-record hash
`ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a` and both
arm prediction hashes. Full machine-readable values and source paths are in
[`robocasa-multitask-ensemble-reconciliation-20261207.json`](../../manifests/pretrained_reuse/robocasa-multitask-ensemble-reconciliation-20261207.json).

The multi-output readout was slightly worse than action-only on the shared
action measure. Its future-video macro error (0.6125) was worse than the
macro-averaged persistence baseline (0.4254): it was worse on three families
but better on NavigateKitchen (0.7230 vs. 0.8553). Thus these auxiliary
losses did not establish overall useful future-video prediction or improved
action quality on this corpus. The stage head's high Accuracy comes with poor
calibration and simulator-derived labels; it is not human correctness.

The action-only input controls support some input sensitivity on this task:
removing video, state, or instruction features worsened its validation
normalized action error, as did reversing temporal order. Shuffling video
within a task had a smaller effect. This remains a task-specific action
imitation result, not calibrated supplied-option Decision quality or evidence
that separate output heads generalize across modalities.

## Data-first decision

Do not repeat the same architecture or rebalance its losses on the already
exposed validation. The next useful work on this data would first define
non-degenerate, source-supported decision targets separately for each family,
freeze their option semantics and group split using training metadata only,
and verify positive/negative support per task and group. In particular, the
current three-way Y-axis options must exclude NavigateKitchen or be replaced by
a justified training-only task contract before any option-quality claim.
That would still be simulated, video/state/text only, and would not satisfy
the audio or natural-media gates.

For the broader objective, use this result to reject the claim that four
different loss heads automatically improve a shared representation. Admit
new data only after the task label is meaningful for every included group,
group identity is independent across splits, and an unimodal baseline can be
compared fairly with the joint input. Prefer improving task and source
coverage over changing the fusion architecture here.

## Reproducibility and scope

This was a metadata/metrics reconciliation over existing pinned artifacts. It
did not read raw media, rerun inference, train, access publisher test or
sealed-audit data, or alter data/features/checkpoints. All source artifacts
remain outside Git.

Machine-readable reconciliation (outside Git):
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-data-quality-audit-20261207-attempt-01\audit.json`
with SHA-256
`c1491c7ad2d5ff2d54c17f06ff2b8dbe83582224557018b1a09d03100c24ed79`.
Its input hashes cover the archive manifest, frozen scene split, media and
action-label audits, action-option semantics, DINOv2 feature metadata, fit
summary, and corrected per-task future-video metrics.

## Earlier records

- [SteamInMicrowave Path A result and limits](R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md)
- [SteamInMicrowave cache integrity and class support](R2_ROBOCASA_PATHA_DATA_QUALITY_AUDIT_20261207.md)
- The expanded DINOv2 feature metadata and four-loss fit summary are in the
  external artifact paths referenced by the machine-readable audit.
