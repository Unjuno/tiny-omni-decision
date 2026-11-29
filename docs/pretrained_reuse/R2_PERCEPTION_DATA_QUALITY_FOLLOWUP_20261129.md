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
(3,198 passed, 14 skipped); the updated CI result remains to be verified.
