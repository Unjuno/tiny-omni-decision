# R2 Perception data-quality follow-up — 2026-11-29

## Scope

This is a data-integrity and runtime preflight for the frozen Perception MCQA
video-text corpus, not a model-quality result. The legacy/reference validation
set was already visible to the project and is not a blind audit. No source
labels, media, frozen corpus rows, model weights, or checkpoints were changed.
No sealed audit data was opened. No model training or checkpoint selection was
performed.

Repository worktree: `codex/r2-intphys-fulltrain-stream-20261128` at source
commit `47c6a8e62e687b41831c7bae304278ef5aae4d8c` (clean before this report).
Source dataset revision: `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.

## Corpus and source-level checks

Frozen corpus hashes at review time:

- Train: 7,392 questions / 1,955 videos; SHA-256
  `d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1`.
- Development validation: 13,994 questions / 4,101 videos; SHA-256
  `6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`.
- Train/validation video identity overlap: zero.
- Exact exposed validation video IDs removed: 1,159. The remaining validation
  is still development data, not a sealed or blind evaluation. Parent
  participant/filming-script identities are unavailable, so independence at
  that level is unknown.

Question-type coverage is highly imbalanced:

| Type | Train questions | Validation questions |
|---|---:|---:|
| Descriptive | 6,144 (83.1%) | 11,505 (82.2%) |
| Explanatory | 852 (11.5%) | 1,882 (13.4%) |
| Predictive | 247 (3.3%) | 317 (2.3%) |
| Counterfactual | 149 (2.0%) | 290 (2.1%) |

Consequently, one aggregate score would mostly measure descriptive questions;
per-type metrics and sufficient predictive/counterfactual examples are required
for any quality claim.

There are 132 normalized question templates in each split. Across splits, 432
exact normalized question-plus-option sets recur (6,070 train rows and 11,108
validation rows are on those sets); 344 shared sets have at least one differing
correct option across videos. This is not, by itself, proof of leakage: the
question is video-conditioned and the labels can legitimately vary with the
scene. It does show that text/template shortcuts and asset-level grouping must
be checked, and that video grounding is necessary.

Three validation questions contain duplicate normalized choices. Two were
present in the media-available review sample. In both, two options are
text-identical, so a single-target multiple-choice label is not well-defined
for those rows. Keep the frozen corpus unchanged; before training/evaluation,
handle these through a documented, predeclared eligibility rule or authoritative
source adjudication. Do not silently rewrite the labels or count the rows as
ordinary accuracy examples.

## Blinded visual label spot-check

A separate exploratory review artifact was created outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-label-audit-20261129-attempt-04`.
It uses only validation videos downloaded at selection time, a fixed seed of
17017, ten unique video groups per reasoning type, and every downloaded
validation row with duplicated normalized choices. The frame-at-selection
contained 2,534 available validation videos and 9,130 eligible questions; the
result has 42 unique videos (10 each counterfactual, explanatory, predictive;
10 descriptive plus two duplicate-choice supplements). This availability-based
sampling frame is not representative of the complete validation set and is not
a blind test.

The answer key was kept in a separate file until the independent visual review
was saved. Review outcomes: 5 clear, 3 probable, 32 uncertain from eight sampled
frames, and 2 invalid duplicate-choice cases. All five clear judgments matched
the source key. Two of three probable judgments matched; one probable
judgment differed and is not sufficient evidence of a mislabeled row. The
uncertain cases were not counted as correct or incorrect. The 42-example sample
cannot estimate dataset-wide label accuracy.

Artifact hashes:

- Frozen validation corpus: `6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`.
- Available-video-ID set at sampling: `530329fb15883bd5ccdfdeed4cbef5e1087eb69a98f1d5c15f0c0bc9c52812d9`.
- Blinded review JSONL: `e7deea2276548ada9b4f6107b30072371e607ff95262bdc2f73f3aa2bb8d819f`.
- Independent review outcomes: `6ad493263c5d49de63ef97d012fc989526ebca84bd5e3e6c22a6bd93d10d4170`.
- Review comparison: stored in `label-audit-comparison.json` under the artifact
  directory; the comparison is validation-only and was not used for training or
  model selection.

## Media coverage and runtime

At the last read-only check, the Perception acquisition process was still active.
It had 2,993 new verified receipts: 206 train and 2,787 validation media files.
The full training media set is available when combined with 1,749 previously
hash-verified train files (1,955/1,955 total); validation media remained
incomplete (2,787/4,101). The full acquisition manifest and full feature cache
were therefore not ready. No live process was stopped or changed.

The pinned VideoPrism base checkpoint, processor, and source revisions were
loaded in a two-video CPU smoke using new output directory
`perception-mcqa-video-smoke-20261129-attempt-04`:

- Model: `google/videoprism-base-f16r288`, Hub revision
  `be719a406d563b66f0ac969e7c94bab8e997c81a`.
- Upstream source commit: `c6eba0ece3dd49a24ffc44582966997a4a59f1d8`.
- Checkpoint SHA-256:
  `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`.
- Smoke status: `PASS_VIDEOPRISM_FEATURE_SMOKE_ONLY`; one train and one
  validation video, zero media-hash overlap; two finite float32 features of
  shape `[8,768]`.
- Elapsed time: 13.38 seconds for both videos, including model startup/JIT;
  peak process working set: 4,202,851,200 bytes. This is too small a sample to
  project full-cache throughput.
- Runtime: Python 3.11.16, JAX/JAXlib 0.6.2, TensorFlow 2.18.1, NumPy 1.26.4,
  PyAV 18.1.0; JAX device list was `TFRT_CPU_0` only.
- Feature-manifest SHA-256:
  `fc91fb569440986039ec4ad7951a020180c4451d834fd4db3678d6d3aa3bd1de`.
  Run metadata SHA-256:
  `997653BC3673963235E09AEA44011579D60346893816D9FE0B0C93D14DE10060`.

A separate `--require-gpu` smoke failed closed before feature extraction because
JAX reported only `TFRT_CPU_0`. The NVIDIA GPU remained occupied by the
unmodified Orbitune process (PID 102132); no Perception GPU extraction or model
training ran. The successful CPU output is explicitly smoke-only and rejected
by the normal feature-cache consumer, so it was not used for training or quality
evaluation.

## Decisions and next gates

1. Keep the existing corpus and its hashes fixed. Do not use this sample to tune
   model, feature, or sampling parameters.
2. Resolve the three duplicate-choice rows by a documented eligibility rule or
   source-backed adjudication before reporting accuracy; preserve original rows.
3. Finish and validate all validation media, then publish the complete media
   manifest and hashes. Do not treat row count alone as complete acquisition.
4. Resolve the pinned local feature-extraction backend: either establish an
   already-supported GPU JAX device without changing the working environment,
   or benchmark a bounded CPU batch before committing to full CPU extraction.
5. Only after media and label gates pass, run the predeclared frozen-feature
   Path A comparisons, reporting per-question-type results and uncertainty.

This follow-up does not establish that the dataset is broadly mislabeled. It
establishes a real duplicate-choice defect in three validation rows, substantial
question-type imbalance, and an unresolved GPU-backend limitation. Those data
and runtime gates take priority over architecture or accuracy tuning.

## Path A eligibility gate follow-up

After the audit, the Path A training entry point was updated to apply an explicit
single-target eligibility rule without editing the frozen corpus. Rows whose
three choices collide after NFKC normalization, case-folding, and token
normalization are excluded from both fit and scored validation. Empty normalized
choices fail closed. Every excluded row is written to
`excluded-nonunique-choice-rows.json` with split, sample ID, video ID, and
duplicate choice positions; the effective configuration records the rule,
counts, and exclusion-file SHA-256. This prevents an undefined target from being
silently scored while preserving the original corpus and feature alignment.

The focused integrity/data-audit and Path A CPU smoke tests pass (14 passed), and
Ruff passes for the changed Python files. Tests ran in the existing system
Python/PyTorch environment; the uv-managed project environment itself has no
PyTorch installed. No experiment training was started, no run output artifact was
created, and no media, model, or checkpoint was changed. The immutable
development corpus and its original hashes remain intact.

## 2026-11-29 complete-media and label-distribution recheck

The full media acquisition subsequently completed in a separate output tree.
The acquisition manifest is `PASS_MEDIA_ACQUISITION` at source revision
`3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`; its SHA-256 is
`8c6546c4d1ed027aa0e8b1f0bc7c8c3554e4bdb39820231e202282be805ef838`.
All 1,955 train and 4,101 development-validation videos (76,655,118,093 bytes)
have verified media receipts. The separately generated feature-input manifest
binds that receipt to the frozen corpus and records zero train/validation video
and media-SHA overlap. Its SHA-256 is
`677331676cde51c11457c4b5c2a7a06b69da4be5a02ca21b1cfd843b362f848c`.
The immutable corpus hashes remain train
`d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1` and
validation `6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`.
This establishes complete, hash-verified media availability; it does not
establish parent participant/script independence or blind validation.

A CPU-only recount of the frozen JSONL found the following correct-option
positions, before the predeclared duplicate-option exclusion: train `[2503,
2495, 2394]` and validation `[4604, 4684, 4706]` for positions 0–2. This is
close to uniform and does not reveal a large global answer-position shortcut.
By question type, train/validation row counts remain descriptive 6,144/11,505;
explanatory 852/1,882; predictive 247/317; counterfactual 149/290. Those are
question counts, not independent sample counts: rows cluster within 1,955/4,101
videos. Predictive and counterfactual coverage is therefore particularly thin;
all reported model metrics must include type-specific support and video-grouped
uncertainty. The validation duplicate-choice rows are all descriptive and are
excluded only in the scoring/training view; the frozen source rows are retained.

## 2026-11-29 WSL GPU feature extraction status (20:04 JST)

The original R1 Windows lock is unchanged (SHA-256
`91012917e8fe29d3a3bedfecc8e3fc641a7a055580bc8c5f4eea1457519c0aad`). For a
separate WSL Python 3.12.3 environment, a derived lock removes only the Windows
local `videoprism` URI and Windows-pinned JAX/JAXLIB lines (JAX 0.6.2 CUDA 12
was installed explicitly), and substitutes `tensorflow-io-gcs-filesystem==0.37.1`
for Windows lock pin 0.31.0 because the latter has no Python 3.12 Linux wheel.
The derived lock SHA-256 is
`ad4820cb7b2e6acecee299c9699b06ffe4b28937bb9ea8d8e6444d222fce13c4`; it also
pins PyAV 18.1.0. The isolated environment reports Python 3.12.3, JAX/JAXLIB
0.6.2, NumPy 1.26.4, TensorFlow CPU 2.18.1, PyAV 18.1.0, and `cuda:0`
(`NVIDIA GeForce RTX 3080 Laptop GPU`, driver 616.92). The existing Windows
environment and its source lock were not modified.

The WSL-specific path manifest is a separate copy of the verified 6,056-record
input manifest, with Windows media paths translated to `/mnt/c` or `/mnt/d`;
all 6,056 paths exist and match recorded byte lengths. Its SHA-256 is
`693cc4c8b19384133c59010c6215c1eb0ca738e90e957b770ea5f670b562b173`; the
original Windows manifest is unchanged. The pinned GPU smoke passed on one
train and one validation video: finite `[8,768]` features, zero media overlap,
and recorded file/tensor hashes. Smoke manifest SHA-256:
`4b1900b9eac5533ab9638df054226d0c79db124602bfe77f5394d7aa6e5a0c8f`.
The first example included 51.8 seconds of compilation; the second warm forward
took 4.1 seconds. These two examples are smoke-only and are not accepted by the
training feature consumer.

Full frozen-feature extraction is now running in a new directory,
`D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-video-wslgpu-features-20261129-attempt-01`,
with `--require-gpu`, the same pinned source/checkpoint, and no model/data
configuration changes. At the last check it had saved 17/6,056 verified
per-video receipts. Three short throughput observations (11, 13, 17 receipts
over 30 seconds) imply a provisional rate of 12 videos/minute, or about 8.4
hours total; this short estimate is uncertain. The extraction process alone
occupied the GPU after the user's configured watcher automatically yielded
the previous GPU process. No other process was stopped manually. No Path A fit
or model evaluation has started yet; the full feature extraction, grouped
quality metrics, and label-to-video correctness remain unmeasured. The source
corpus and labels remain unchanged.

The first pushed commit's CI failed during test collection because its workflow
installed only `.[dev]`, while two existing CPU test modules import PyTorch.
The workflow now installs the project's compatible CPU PyTorch 2.6.0 wheel
before test collection. Subsequent attempts showed that CPU helper tests also
exercise pinned Transformers APIs, so CI now installs the declared Transformers
5.6 line. Importing training helper functions no longer eagerly imports model
dependencies. The CI runner also exposed a validator that recognized only the
host OS path syntax; it now accepts absolute POSIX and Windows media paths
consistently. A subsequent CI run exposed eager PyAV imports in video helper
modules; PyAV is now imported only by frame decoding or the extraction entry
point. The 3,159 passing CI tests then left one numerically exact tensor equality
that was sensitive to CPU summation order; it now checks the same invariant with
a `1e-6` absolute tolerance. The next run found a second permutation-invariance
test failing on a `1.49e-8` CPU rounding difference; its numerical tolerance is
now `1e-7`. The affected import-only tests passed locally with Transformers,
PyAV, and psutil deliberately blocked. The full local suite previously passed
(3,198 passed, 14 skipped). GitHub Actions run 5356 for source commit
`0361b7e10f9270565e8badced95abe480287c240` completed successfully; the pending
documentation-only commit will receive its own run after push.

## 2026-11-29 blinded label-audit and extraction update (20:24 JST)

The first real CLI invocation of `audit_perception_mcqa_video_labels.py` failed
before rendering because `main()` passed the parser's `video_manifest` keyword
to `build_audit()`, whose parameter is `video_manifest_path`. No output or
answer key was created by that failed attempt. The CLI now maps the argument
explicitly, with a regression test. The focused test file passes (4 tests), and
Ruff passes for the script and test.

The fixed, preselected audit packet completed with seed 17017: 40
reasoning-type-stratified random validation questions plus the three known
duplicate-choice supplements, from 43 unique video groups. It binds to the
frozen validation hash and complete media manifest. The packet and answer key
are separate. The independent visual reviewer saved and hashed its outcomes
before opening the key:

- Blind outcomes SHA-256: `c0f1e04c64431bc0ed6cc61134618520b838d59580651ea142e66836e0406e8b`.
- Answer key SHA-256: `60d6566b743c9ade07c827c4cfb57da0c2c9d118225b0d028b9af908fba62b83`.
- Comparison SHA-256: `288cb41c52f6bd6004ec0b78abf449286ba29808bae43beb7dde488db3e88e5c`.

Among the 40 random unique-video cases, the assistant visual reviewer marked 6
clear, 3 probable, and 31 uncertain from eight sampled frames. The three
duplicate-choice supplements were treated as invalid for single-target
judgment. After freezing those predictions, the source key matched 5/6 clear
and 1/3 probable answers. One `clear` prediction disagreed and may be reviewer
error; the probable disagreements may reflect either reviewer uncertainty or
label/scene ambiguity. This deliberately small, type-stratified AI review is
not a label-accuracy estimate and does not establish that any source label is
wrong. It demonstrates that sparse sampled frames often do not support a
confident independent judgment, so no row relabeling or broad task-quality
claim is warranted. The frozen corpus, media, labels, and original answer key
were not modified.

At 20:24 JST, VideoPrism GPU extraction had produced 189/6,056 per-video
receipts in new output `perception-mcqa-video-wslgpu-features-20261129-attempt-01`;
the final feature manifest was not yet present. The pinned checkpoint/source,
WSL manifest, frame sampling, and Path A configuration remain unchanged. No
training or model-quality evaluation has run. Current next gates remain full
feature extraction, cache/split/hash verification, then the predeclared
five-arm validation comparison with per-reasoning-type and video-grouped
uncertainty reporting.

## 2026-11-29 extraction checkpoint (20:30 JST)

The same live extraction process (WSL PID 357) remains active; it has written
232 feature files from 6,056 expected videos. The latest receipt is
`video_11281`, with a finite `[8,768]` feature tensor and both media and output
hashes recorded. This is an execution checkpoint only: no partial feature set
is eligible for fitting, no final manifest exists, and no model-quality claim
is available. Throughput since start is approximately 8.1 videos/minute; the
full-run ETA remains uncertain and is on the order of twelve hours. Continue
to prioritize completing and validating the frozen media/features before
starting any fit; do not infer model or label quality from this progress.

## 2026-11-29 source-design review and uncertainty reporting

The [official benchmark paper](https://storage.googleapis.com/dm-perception-test/perception_test_report.pdf)
and [publisher repository](https://github.com/google-deepmind/perception_test)
clarify the source design: questions were written by the research team per
video-script type; script variations were filmed by crowdsourced participants,
and the corresponding answers were supplied by crowdsourced participants.
The benchmark describes 37 scripts and a video-held-out generalization regime.
This makes repeated question/option patterns across video splits an intended
part of the benchmark, not by itself evidence of accidental row leakage. It
does **not** show whether this frozen subset is disjoint by script variation,
participant, or recording session, nor does it independently adjudicate each
released answer against its media. The local corpus rows do not carry those
linkage IDs. Accordingly, the 344 repeated question/option sets whose correct
option changes across splits remain useful evidence for video-specific
grounding, while the 88 without an observed answer change and all individual
labels remain unresolved by that statistic.

Before the fixed five-arm fit, the evaluation code was tightened to emit
video-cluster paired-bootstrap Accuracy intervals separately for each
reasoning type, in addition to the overall interval. This is diagnostic only:
it changes neither training, validation rows, the checkpoint selector, nor
model selection. It makes the sparse predictive/counterfactual support
visible in the uncertainty report instead of letting descriptive-heavy
aggregate uncertainty stand in for every task type. The helper and its
determinism/support regression test are in the Path A trainer test module;
focused Ruff passes. The local focused pytest invocation could not collect
because this isolated Windows worktree has no PyTorch installation; the
repository CI is the authoritative test path for that dependency-bound test.

## 2026-11-29 train-only text-pair baseline

To quantify the consequence of the complete question-template overlap before
any neural fitting, a fixed Laplace-smoothed lookup scored each validation
option using only the train frequency of its normalized `(question, option)`
pair. It used no video features, excluded the same three duplicate-choice
validation rows, loaded no sealed audit, and was not used for model selection.
The CPU implementation is `scripts/audit_perception_mcqa_text_pair_prior.py`;
its three focused tests pass and Ruff passes.

On 13,991 eligible validation questions, the text-pair prior scored 55.11%
overall Accuracy and 55.52% macro reasoning Accuracy (uniform chance is
33.33%). By type: descriptive 54.71% (11,502 rows), explanatory 57.76% (1,882),
predictive 44.79% (317), and counterfactual 64.83% (290). Overall NLL/Brier/ECE
were 0.9021 / 0.5527 / 0.0659; macro reasoning NLL/Brier/ECE were 0.9060 /
0.5457 / 0.0847. Train had observed 86.49% of validation question-option
pairs; all three pairs were seen for 11,666 questions. These results show a
substantial text-association signal and justify retaining a text-only model
control. They do not estimate independent generalization: the lookup is
trained on the same frozen train labels and scored on the reused development
validation, with repeated script questions. They also do not establish whether
any individual source label is correct.

The result is preserved at
`D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-text-pair-prior-audit-20261129-attempt-01`.
`summary.json` SHA-256 is
`28ed0517445091aa59d30e5863788065f38c849fbb3805d0db6d129d3131e982`; the
ordered per-example predictions hash to
`eb5bd72e01a7075e7c461e1d79f5bdc2f2dcdf2436bce38a0da4440420ad6c65`.
Inputs are bound to train hash
`d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1` and
validation hash
`6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`.

## 2026-11-29 incremental feature-integrity checkpoint (20:46 JST)

The live extractor had written 345 receipts when an independent read-only
integrity replay called the extractor's `_load_progress` verifier against the
frozen 6,056-record WSL manifest. All 345 unique split/video keys matched the
expected media SHA; every file remained inside this run directory, matched its
recorded file SHA, loaded as finite `[8,768]` float32 features, and matched the
recorded tensor SHA. No error was reported. The same live PID 357 continued
without interruption and advanced to 347 receipts immediately afterward. This
is an incremental cache-integrity check, not the full-corpus gate; fitting
remains prohibited until extraction is complete and the final manifest and
split/asset checks pass.

## 2026-11-29 incremental feature-integrity checkpoint (21:02 JST)

At the next read-only replay, `_load_progress` validated 453 unique receipts
against the same frozen 6,056-record media manifest. Every feature remained
within the dedicated attempt directory, matched both recorded hashes, and was
finite with shape `[8,768]`; recorded source media hashes matched their
manifest entries. The process had 456 receipts immediately after this replay
and remained alive (WSL PID 357). The run is still in the train portion, with
no validation features or final manifest yet. This confirms only the cached
prefix; no fit or validation metric is available at this stage.
