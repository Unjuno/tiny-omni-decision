# FLEURS OOV lexical transcript Path A — 2026-12-01

## Outcome and interpretation

This is a seed-17, frozen-feature fit for one exact spoken-transcript matching
task. It adds previously unused source transcripts to fit and constructs a new
development cohort from previously unused OOV train-source transcripts. It is
not broad audio understanding, general multimodal quality, or a blind test.
The shared-latent / multi-output proposal remains unsupported by this task.

Compared with the prior successful FLEURS Path A fit (767 train sentence
groups / 1,343 recordings; 68 exposed dev groups), this run used 986 train
groups / 1,728 recordings (+28.6% / +28.7%) and 109 new dev groups / 191
recordings. The added train groups include 216 previously unused OOV groups;
the new dev candidate transcripts came from a disjoint set of 197 previously
unused OOV groups. The new task's train and dev have zero source-group, audio,
and normalized option-text overlap. FLEURS official dev/test and sealed audit
were not opened.

Hard negatives are lexical/length-based, not phonetic: same normalized word
count, character-length ratio at least 0.85, at least one shared token, ranked
by vocabulary Jaccard. This does not establish phoneme similarity. Metadata
heuristics are near 25% chance on the new dev cohort, but group-level
uncertainty remains understated because distractor source transcripts are
reused across target groups.

## Data-dependence follow-up

A metadata-and-saved-prediction-only audit found 118 unique random and 120
unique lexical-hard distractor source groups for the 109 target sentence
groups. Joining targets that share a distractor source across either condition
produces only 13 connected components (sizes 14, 13, 12, 11, 10, 8, 8, 7, 7,
6, 6, 4, 3). Thus, 109 sentence groups are not 109 independent source units.
Speaker IDs are absent, so this graph does not cover possible speaker-level
dependence.

A paired component bootstrap (10,000 replicates, seed 17; resampling the 13
connected components) was run on the already exposed saved predictions. For
new joint minus old joint, the random-condition Accuracy difference was
+7.34 points (95% percentile interval +0.94 to +13.39 points), and lexical-hard
was +15.60 points (+6.82 to +23.48). NLL differences were -0.378
(-0.576 to -0.214) and -0.447 (-0.678 to -0.197), respectively. These
intervals are coarse with only 13 components and remain affected by selecting
the new checkpoint on the same dev cohort. They are not blind generalization
intervals and do not establish a causal benefit from added training data.

Joint minus text-only Accuracy differences were +32.11 points (+23.91 to
+40.79) random and +27.52 (+17.17 to +39.33) lexical-hard. Joint NLL was lower
by 0.357 (interval -0.544 to -0.180) and 0.310 (-0.506 to -0.130). ECE was
higher for joint than text-only in both conditions, indicating greater
confidence error despite better accuracy/NLL. This reinforces the need for
calibration and a separately frozen evaluation cohort. The analysis loaded no
model, fit no weights, and did not access official FLEURS dev/test or sealed
audit. Exact hashes and all metrics are in
`manifests/pretrained_reuse/fleurs-transcript-oov-distractor-dependence-20261201.json`;
reusable CPU code and tests are in
`scripts/pretrained_reuse/audit_fleurs_oov_distractor_dependence.py` and
`tests/test_fleurs_oov_distractor_dependence.py`. The audit code is pinned by
SHA-256 `82b549c7b128685e792eff6870d596e27a6beed105d748434c8e4dfc4fe27a34`
against parent commit `3a00890041064154badb99902743dd67776443db`.

The source-group inventory also shows that no untouched English FLEURS train
group remains for another split: the union of the original attempt-07 fit and
dev-candidate pools with the OOV extension pools is exactly the 1,476 sentence
IDs in the pinned train TSV (zero missing, zero outside). The current train
TSV SHA-256 is `3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852`.
The pool manifests are pinned at
`9c1d215a6ea8c72dd34ed37340a209da430e5037fd911ba39f3c4551539ad68e` and
`0271771f82cdcaf981d407b9eede505275129c9e8d0c59ef6174cb1a20d63529`.
Consequently, do not carve another “fresh” validation cohort out of this train
split. The official FLEURS dev split is a separate 150-group source but its
metadata was already inspected; it is not a sealed audit.

## Selected and reference results

Every row is sentence-group averaged over 109 exposed development groups;
chance is 25%. The old checkpoint was evaluated on the same new IDs after
selection of the new checkpoint, without fitting or checkpoint selection.

| Model | Options | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---|---:|---:|---:|---:|---:|
| New joint, selected epoch 10 | Random length-matched | 55.05% | 1.0356 | 0.5893 | 0.1709 | 0.7141 |
| New text-only, selected epoch 1 | Random length-matched | 22.94% | 1.3887 | 0.7512 | 0.0270 | 0.2564 |
| Old joint checkpoint, inference-only | Random length-matched | 47.71% | 1.4115 | 0.7259 | 0.2560 | 0.7048 |
| New joint, selected epoch 10 | Lexical-length hard | 57.80% | 1.0747 | 0.5838 | 0.1587 | 0.6882 |
| New text-only, selected epoch 1 | Lexical-length hard | 30.28% | 1.3847 | 0.7492 | 0.0468 | 0.2560 |
| Old joint checkpoint, inference-only | Lexical-length hard | 42.20% | 1.5218 | 0.7559 | 0.2784 | 0.7004 |

The selected new joint model is better than the old reference in accuracy on
both conditions. Across both conditions the new model also has lower NLL,
Brier, and ECE than the old reference.
These are descriptive same-dev comparisons: checkpoint selection used these
same 109 groups, and no paired interval was computed for old-vs-new. They do
not estimate blind generalization. The text-only control remains close to
chance, and all accuracies are far below the project's aspirational 95–98%.

The new joint checkpoint's audio interventions fell to chance-like accuracy:
zero-audio scored 25.69% / 25.69% (random / hard), and group-shuffled audio
scored 24.77% / 26.61%. This supports audio dependence for this constructed
task; it is not evidence of broad audio reasoning.

## Learning curve and accounting

Only the 344,321-parameter scorer was trained. Whisper-tiny (37,760,640
parameters) and MiniLM-L3 (17,389,824) stayed frozen, for 55,494,785 total
resident parameters. Selected checkpoints were chosen by minimum mean
validation sentence-group NLL over both conditions; checkpoint reload parity
passed.

| Arm | Epoch | Train CE | Train Brier | Dev macro group NLL |
|---|---:|---:|---:|---:|
| Joint | 1 | 1.3814 | 0.7476 | 1.3813 |
| Joint | 5 | 0.7055 | 0.3774 | 1.1588 |
| Joint | 9 | 0.1446 | 0.0524 | 1.0752 |
| Joint | **10 selected** | 0.1005 | 0.0300 | **1.0552** |
| Joint | 11 | 0.0702 | 0.0171 | 1.0626 |
| Joint | 18 stopped | 0.0127 | 0.0006 | 1.1228 |
| Text-only | **1 selected** | 1.3875 | 0.7507 | **1.3867** |
| Text-only | 9 stopped | 1.3408 | 0.7248 | 1.4091 |

Joint training completed 18 epochs / 972 updates, with 62,208 condition-row
exposures. The selected epoch 10 checkpoint used 540 updates / 34,560
condition-row exposures. Text-only completed 9 epochs / 486 updates, with
31,104 exposures; its selected epoch 1 used 54 updates / 3,456 exposures.
Each epoch included 1,728 unique recordings and 3,456 rows (two conditions).
These exposure counts are not counts of unique examples across the whole run.

The joint training CE continued to fall while validation NLL worsened after
epoch 10, so overfitting is present. Text-only stayed near chance. The
selected-checkpoint results are therefore validation-selected and optimistic.
The two encoder files plus joint readout occupy 222,010,464 bytes before
tokenizer/runtime; this exceeds the provisional 200 MB package target.

## Reproduction and artifacts

- Branch: `codex/r2-data-quality-priority-20261130`.
- Run source commit: `b0747040ee6a1cf9ce6a28fa8f10b6cc8f43d74d`, with the
  fitter/preflight implementation uncommitted at launch. Effective config
  records its dirty state and exact script/support hashes.
- Frozen manifest file SHA-256:
  `0271771f82cdcaf981d407b9eede505275129c9e8d0c59ef6174cb1a20d63529`;
  canonical payload SHA-256:
  `0e80498559509ea1f56fdd4686984c6787cce5a081f415f9125062980c2a2d8a`.
- Effective config SHA-256:
  `d45d487caf3978f0c31c5c093b31cdebc008495bd5dc11c4a86ff5484b74c65d`.
- Train archive SHA-256:
  `5f4491948c2bd29ac00f4b8afae2378f0a1dcdde4041b5cd284a80dff01fa9f5`.
  The new dev recordings are from this same pinned train archive; the fitter
  verifies their IDs against the train archive rather than official dev.
- Model revisions: Whisper-tiny
  `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`, MiniLM-L3
  `4ca70771034acceecb2e72475f72050fcdde4ddc`; weights were hash-verified.
- Runtime: RTX 3080 Laptop, Python 3.11.9, PyTorch 2.6.0+cu124,
  CUDA 12.4, Transformers 5.6.2, safetensors 0.8.0, SDPA, float32;
  56.61 seconds, 377,683,968-byte peak allocated VRAM, cloud cost $0.
- Run output:
  `C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-patha-oov-v0-attempt-02`.
  Joint checkpoint SHA-256:
  `fddc4d8a5c1e95e8061d20ce410926758d64ae3d2636785e19cdb8db7cdc87d4`;
  text-only checkpoint SHA-256:
  `b82fc58b1294ca64a792e2047b5215d01c6765e46e04800f885209d18dd83bdc`.
- Old joint reference checkpoint SHA-256:
  `34670a31b5a204636b97b367b8c0c6fc5c4358925a5a34af6eeb24717853375f`.
  Inference-only CPU comparison output:
  `C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-oov-oldckpt-eval-20261201-attempt-01`;
  predictions SHA-256 `38d0f47f8a5e6c3674449de38a5cbedf1e75fdc9691ac1d3983051f016ae5c9b`.
- First fit invocation was blocked before optimization because it supplied the
  official dev archive for train-source OOV dev IDs: 0 optimizer steps, no
  checkpoint/predictions. Its failure receipt is preserved in
  `...\fleurs-transcript-patha-oov-v0-attempt-01\attempt-failure.json`;
  the fitter now accepts an explicit archive source split and verifies it.

No sealed audit, FLEURS official dev/test, extra seed, quantization, new model
branch, or additional training was used for the reference comparison. External
checkpoints, caches, archives, and manifests remain outside Git and were not
overwritten.

## Remaining gates

This result supports the user's data-first emphasis: expanding unique data
helped the selected model exceed the prior checkpoint descriptively on a
larger OOV-derived dev cohort. Because the new checkpoint was selected on that
cohort, the measured gain is not a clean causal estimate of added data or
proof that more data alone solves the task. Reused distractor transcripts
also couple target groups, speaker identity is unavailable, and the domain is
read speech exact-transcript matching. Do not add more architecture from this
result. The next evidence should be a newly frozen, sufficiently sized,
independently grouped evaluation cohort with human-verified audio decisions;
do not repeatedly tune on the 109 exposed groups. R0–R8 and the cross-modal
95–98% goal remain open.
