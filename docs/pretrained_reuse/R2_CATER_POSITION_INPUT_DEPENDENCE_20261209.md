# CATER position-head input-dependence diagnostic — 2026-12-09

## Question

Does the already-fitted frame-24 XYZ auxiliary head produce video-specific
predictions beyond a slot-only location prior, when the control video has the
same visible-object slot pattern? This is a diagnostic of the existing
multi-output readout, not a new quality benchmark or training run.

## Data correction and integrity

The prior status check looked for CATER caches under the D: artifact root and
incorrectly reported them missing. The immutable artifacts were present under
`C:\CodexArtifacts\pretrained-reuse-r2-local\`; no cache was recreated or
changed. The corrected run verified the recorded metadata/checkpoint hashes,
the ordered TRAIN feature and target ID files byte-for-byte, unique video IDs,
mask-derived counts, array shapes, and finite inputs/targets. The exact input
hashes are in the machine-readable manifest.

Only the existing TRAIN cache was opened: 31,752 unique video IDs. The count
support is 3: 1, 4: 486, 5: 5,247, 6: 5,319, 7: 5,363, 8: 5,396, 9: 5,339,
10: 4,601. The original 11-way count task still has no TRAIN support for 0–2
and only one example for 3. Those are data/task support limits; this audit did
not relabel or remove examples.

The DINOv2-S cache stores eight frame vectors. Inference used only indices
0–6 (frames 17–23); frame 24 features were excluded. Frame-24 labels and
mask-aligned position targets were used only for scoring. No official
validation arrays, sealed audit, or official test payload were loaded.

## Method

The selected checkpoint was loaded read-only on CPU. For each TRAIN video,
the matched prediction was compared with its visible XYZ targets. A control
deranged model predictions among videos with the exact same frame-24
visibility mask, preserving both count and every visible slot. A second
control used a leave-one-video-out per-slot TRAIN coordinate mean. All three
conditions were scored on the same 31,720 eligible videos / 234,648 visible
slots; 32 singleton visibility patterns could not form a donor pair and were
excluded from all paired comparisons.

Paired percentile intervals resampled video identities 2,000 times (seeds
17018 and 17019). Because there is one row per video, this is a video-level
descriptive bootstrap. It does not account for possible shared simulator
generation factors across different videos.

## Result

Lower XYZ MAE is better; coordinate units are the values in the pinned CATER
target arrays.

| Prediction condition | Video-macro XYZ MAE | Coordinate-micro XYZ MAE |
|---|---:|---:|
| Correct video prediction | **1.13337** | **1.14586** |
| Different video, exact same visibility mask | 1.24966 | 1.25131 |
| Leave-one-video-out slot mean | 1.22109 | 1.22697 |

For the matched video prediction, per-axis coordinate-micro MAE was 1.54311,
1.55403, and 0.34043. The donor-minus-matched video-macro difference was
0.11629 (95% bootstrap percentile interval 0.11469–0.11789). The
slot-mean-minus-matched difference was 0.08772 (0.08663–0.08883).

These TRAIN-only results show that the fitted position head carries
input-specific signal on examples it was trained on; it does better than a
control that retains the exact object-slot pattern and than a slot-only mean.
They do not show that the head generalizes: the checkpoint was fit on these
same 31,752 videos, so memorization is possible. They also do not validate
simulator XYZ as a useful real-world task, measure the primary Decision
quality, or justify adopting the auxiliary loss. Matched absolute errors
remain substantial on the reported target scale.

## Execution and artifacts

- Source revision: `google-deepmind/multi_object_datasets@a32c3bcbb4c75cb7243894d45fb6f226cd906f65`.
- Encoder revision: `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`.
- Checkpoint SHA-256: `723d6762813682828304a47388676d25152cd821fdb26fc3712ea48507b59ca8`.
- Script: `scripts/pretrained_reuse/audit_cater_position_input_dependence.py`.
- Output: `C:\CodexArtifacts\pretrained-reuse-r2-local\cater-position-input-dependence-20261209-attempt-03\`.
- Device: CPU; Python 3.11.9; PyTorch 2.6.0+cu124; elapsed 2.30 seconds; no training or GPU use.
- `result.json` SHA-256: `46a89d8b2c9721240d261c438e43225c3e39e1c9b88684a961885bc37d18eda5`.
- `predictions.npz` SHA-256: `e5cabb0e0a163a00003691cfe08105ca502810c31146393a4c343ac9535cdc1c`.

Attempt 01 is preserved as an initial exploratory run. Attempt 02 added an
explicit byte-for-byte comparison of the feature and target TRAIN ID files.
The first CI run then found that importing PyTorch at test-collection time
made this CPU-only utility test require a GPU-training dependency; PyTorch was
moved inside the execution function. Attempt 03 repeated the audit after that
fix and is the canonical result. All three runs have the same point estimates;
attempts 02 and 03 have identical prediction-array hashes. Existing
feature/target caches, best/final checkpoints, and prior reports remain
read-only.

## Next data gate

Do not add more heads or claim multimodal quality from this diagnostic. A
generalization claim for this auxiliary branch requires a new group-disjoint
video cohort with the same exact target contract, plus an evaluation task that
is relevant beyond synthetic object coordinates. The current CATER count task
also needs a separately specified label contract if unsupported options 0–3
are to be used; this audit deliberately made no such task change.
