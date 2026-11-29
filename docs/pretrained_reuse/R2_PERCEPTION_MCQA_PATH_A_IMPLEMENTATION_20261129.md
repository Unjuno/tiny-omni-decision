# Perception Test frozen-feature Path A implementation status

## Extraction progress — 2026-11-30 02:53 JST

PID 357 is live at 3,613/6,056 receipts (2,443 remain). The final feature
manifest is absent. The multi-task runner's read-only GPU preflight observed
occupied compute processes and refused to start without a cooperative HotGPU
reservation. No model training has started.

## Extraction progress — 2026-11-30 02:26 JST

PID 357 remains active. The lightweight receipt count rose from 3,361 at
02:24:37 to 3,374 at 02:25:50. The final manifest and one complete cache
integrity replay are still pending; no Path A fitting or validation evaluation
has started.

## Shared-latent auxiliary-head prototype — 2026-11-30

The current Path A experiment already compares a text-conditioned temporal
cross-attention readout with other Decision readouts and records an unweighted
logit-mean ensemble as a secondary diagnostic. It does not yet train multiple
objectives through one shared representation.

A separate prototype now has three outputs from one **causal** video LSTM: the
text-conditioned Decision output, a framewise action-classification output, and
a next-frame VideoPrism-feature prediction output. The action target uses the
pinned Perception `action_localisation` annotations and existing eight sampled
frame features. Its loss is evaluated only at sampled frames covered by an
annotated action segment; uncovered frames are ignored instead of being treated
as verified negatives. Overlapping annotated actions form a soft categorical
target. The internal prediction head uses a cosine loss against the detached
next-frame feature. A diagnostic computes the cosine between Decision and action
gradients on shared temporal parameters, so gradient conflict can be measured
before considering a mitigation such as PCGrad. The separate runner
`scripts/train_perception_shared_multitask.py` implements three matched arms:
Decision-only, Decision+prediction, and Decision+action. They share the same
seed, initialization, Decision batches, update budget, and MCQA selector; the two
auxiliary losses are not combined in this first comparison. Auxiliary weights
are derived from initial shared-LSTM gradient norms on the first seeded training
batches, without consulting validation.

CUDA execution is fail-closed through the repository's native HotGPU gate. The
runner checks for an idle GPU or a valid reservation inherited from
`scripts/run_with_hotgpu_guard.py`, verifies the active process list and requires
12 GiB of child-visible free memory. Launch it through that guard only after the
current frozen-feature extraction and baseline have completed; a direct CUDA
launch while Orbitune or another compute process is active is rejected.

This is currently an architecture/loss prototype, **not a trained candidate**.
The source audit found 12,500 action segments across 1,906 train videos, with
7,168 (57.34%) intersecting the eight sampled frames; the four least-covered
classes and four classes with fewer than five segments require explicit
per-class reporting. The runner pins the all-train archive and official
development all-validation archive by SHA-256 and reports only conditional
classification on annotated sampled frames; it does not claim complete action
localization because unlabeled frames remain unknown. Audio, drawing, and
general movement-generation heads are not supported by this particular frozen
corpus/cache. No such labels or features will be fabricated. The runner has only
passed CPU tests and CLI import/syntax checks; it has not trained. First finish
the predeclared Path A baseline and its complete feature integrity check, then
run this comparison in a fresh output directory. Do not merge it with the
baseline ensemble or use it for product promotion.

The prototype's CPU-only tests verify that the branches reach the same temporal
LSTM, action target alignment matches the frozen frame sampling, the action
branch is causal, unlabeled frames receive no gradient, prediction targets are
detached, and gradient cosine is finite. They are architectural checks, not
data-fit evidence.

## Extraction progress — 2026-11-30 01:45 JST

Receipt count increased from 2,981 at 01:38:55 to 3,031 at 01:44:46 (50 videos
in 351 seconds, approximately 8.5/min). PID 357 remains active on validation
features, with 3,025 expected records remaining. The final manifest is pending;
the planned full-prefix integrity replay remains deferred until extraction is
complete.

## Extraction progress — 2026-11-30 01:39 JST

Receipt count rose from 2,939 at 01:34:11 to 2,981 at 01:38:55 (42 videos in
284 seconds, about 8.9/min). The fixed 6,056-record manifest has 3,075
remaining receipts. PID 357 remains active on validation extraction. The final
manifest and full integrity check are pending.

## Extraction progress — 2026-11-30 01:34 JST

Receipt count rose from 2,898 at 01:29:36 to 2,939 at 01:34:11 (41 videos in
275 seconds, about 9.0/min). PID 357 remains active on validation features,
with 3,117 records outstanding. The final manifest has not been created. No
full-prefix hash replay was run during the live extraction.

## Extraction progress — 2026-11-30 01:30 JST

Receipt monitoring advanced from 2,857 at 01:25:00 to 2,898 at 01:29:36 (41
videos in 276 seconds, about 8.9/min). PID 357 remains active. There are 3,158
expected records remaining out of 6,056. No full-prefix hash replay was run
while the extractor is active; final full verification remains pending.

## Extraction progress — 2026-11-30 01:25 JST

Receipt count increased from 2,804 at 01:19:14 to 2,857 at 01:25:00, or 53
records in 346 seconds (~9.2/min). PID 357 continues to append validation
features. 3,199 manifest records remain. The final manifest, full integrity
replay, and Path A fit/evaluation are still pending.

## Extraction checkpoint — 2026-11-30 01:19 JST

Receipt count increased from 2,780 at 01:16:46 to 2,804 at 01:19:14, or 24
videos in 148 seconds (approximately 9.7/min). PID 357 remains active on
validation extraction. There are 3,252 expected records remaining. D: showed
about 189 GB free. No final manifest exists and no incremental full-cache hash
replay was performed.

## Extraction progress — 2026-11-30 01:08 JST

Lightweight receipt observations advanced from 2,660 at 01:04:07 to 2,695 at
01:07:51, about 9.4 videos/min across 224 seconds. The run remains live under
PID 357 and the newer records are validation videos; no full prefix replay was
performed. Train features are complete. By receipt count, 3,361 validation
records remain; final manifest creation and a single full hash validation are
still pending. Last independently replay-verified prefix: 2,448 records.

## Throughput check — 2026-11-30 00:59 JST

Three light observations were 2,592 (00:56:48), 2,601 (00:57:54), and 2,613
(00:59:09), averaging 8.94 videos/min over 141 seconds. About 3,443 records
remain, giving a rough straight-line estimate of 6.4 hours. The extraction is
still active under PID 357. To avoid duplicate reads on the same 9P-backed D:
volume, no full-prefix replay was run; the last independently replay-verified
prefix is 2,448. One complete receipt/hash check remains scheduled after final
manifest creation.

## Throughput update — 2026-11-30 00:54 JST

Three lightweight receipt observations were 2,549 at 00:51:51, 2,560 at
00:53:20, and 2,571 at 00:54:27. The measured aggregate was 22 videos in 156
seconds (8.46/min). At 3,485 records remaining, a straight-line extrapolation
is about 6.9 hours, but these short windows fluctuate and the value is only a
planning estimate. PID 357 remains live. No full-prefix hash replay was run;
the last independently verified prefix is 2,448. A single full verification
will run after extraction finalizes its manifest, avoiding repeated D-drive/9P
reads during the active run.

## Throughput and integrity-monitoring policy — 2026-11-30 00:47 JST

Three live receipt samples were 2,478 (00:44:24), 2,490 (00:45:44), and 2,502
(00:46:58), a measured 9.35 videos/min over 154 seconds. The 3,554 remaining
records would take about 6.3 hours at that pace, before variability and final
validation; this is a short-window estimate, not a completion guarantee. PID
357 remained live and I/O counters advanced. The most recent full-prefix replay
took several minutes on the same D-drive/WSL 9P storage used by extraction, so
repeated full scans could add I/O contention. Stop running incremental full
hash replays during extraction; monitor receipt count/mtime and PID sparsely,
then run the full receipt/hash validation once against the finalized manifest.
The last verified prefix is 2,448 (1,955 train, 493 validation); newer receipts
are protected by the extractor's own per-record file/tensor hash receipts but
are not independently replay-verified yet.

## Validation integrity and transient I/O wait — 2026-11-30 00:34 JST

A read-only replay verified 2,403 receipts against the frozen manifest: all
1,955 train and 448 validation videos. Expected keys, split/media identity,
output-contained paths, file/tensor SHA-256, finite values, and `[8,768]`
shapes passed. The active process reached 2,425 receipts afterward. PID 357
briefly showed WSL `p9_client_rpc` I/O wait; process read counters and receipt
updates continued, so it was not considered stopped. The remaining 3,653
validation features and final manifest are pending; Path A evaluation has not
started.

## Validation feature progress — 2026-11-30 00:24 JST

A read-only cache replay verified 2,309 records against the pinned manifest:
1,955 train videos and 354 validation videos. Expected key membership, unique
split/video keys, source-media identities, output-contained paths, file/tensor
SHA-256, finiteness, and `[8,768]` shape passed. The live process advanced to
2,327 records afterward; those 18 newer records are not included. The remaining
3,747 validation features and final manifest are pending.

## Validation feature progress — 2026-11-30 00:20 JST

A read-only integrity replay verified 2,269 receipts: the full 1,955-video
train split and 314 validation videos. The replay checked expected manifest
keys, split and media identities, output-contained feature paths, file/tensor
SHA-256, finite values, and `[8,768]` shape. The live run reached 2,288
receipts afterward, leaving those 19 receipts outside this verified count.
Validation extraction and final manifest generation continue; model evaluation
has not started.

## Validation feature progress — 2026-11-30 00:15 JST

The integrity replay verified 2,220 receipts: all 1,955 train videos plus 265
validation videos. It rechecked manifest key uniqueness and expected membership, split and source
media identity, output-contained paths, file/tensor SHA-256, finite values, and
`[8,768]` shape. PID 357 advanced to 2,239 total receipts after the replay;
those later receipts are not yet covered by this verification. The remaining
3,836 validation features and final manifest are pending. No fitting or scored
evaluation has started.

## Validation feature progress — 2026-11-30 00:04 JST

A read-only `_load_progress` replay verified 2,113 receipts against the frozen
6,056-video manifest: all 1,955 train videos plus 158 validation videos. Unique
keys, split and media identities, output-contained paths, feature and tensor
SHA-256, finite values, and `[8,768]` shape all passed. PID 357 advanced to
2,131 receipts afterward, which are not included in the verified prefix. The
remaining 3,943 validation videos and final manifest are pending. No model fit
or validation score has been produced.

## Validation feature prefix — 2026-11-29 23:59 JST

A read-only `_load_progress` replay verified 2,053 receipts against the pinned
manifest: all 1,955 train videos plus 98 validation videos. It rechecked unique
split/video keys, source-media identity, output-contained feature paths,
feature-file/tensor SHA-256, finite values, and exact `[8,768]` shape. The live
extractor advanced to 2,072 total receipts (117 validation) shortly afterward;
those later receipts are not included in the verified count. PID 357 remains
active. The remaining 4,003 validation features and final manifest are pending.
Path A fit and scoring have not started.

## Train feature milestone — 2026-11-29 23:49 JST

The original train-first extraction crossed into validation. A read-only
`_load_progress` integrity replay verified 1,965 receipts against the pinned
6,056-video manifest: all 1,955 train videos and the first 10 validation
videos. It checked unique split/video keys, source-media identities,
output-contained paths, file/tensor SHA-256 values, finite arrays, and exact
`[8,768]` shape. The live run advanced to 1,982 receipts during follow-up; those
newer receipts are not included in the verified count. PID 357 remains active.
The other 4,091 validation features and final manifest remain pending; no
Path A training/evaluation has started.

## Extraction throughput and remaining work — 2026-11-29 23:22 JST

A CPU-only summary of 1,677 receipts in the still-running pinned extraction
measured mean decode 3.146 s/video, forward 3.666 s/video, and preprocessing
0.015 s/video; decode and forward medians were 2.686 and 3.286 seconds. Both
stages contribute materially, so the data do not justify attributing the delay
only to media decoding. The process remained unchanged. At the next count, 1,681
of 6,056 records were present; the manifest is train-first, leaving 274 train
videos and 4,101 validation videos. A decode+forward-only extrapolation at these
means is about 8.3 hours, excluding startup, disk I/O, and other overhead. Treat
this as a rough planning estimate; throughput may vary. It is not an ETA promise.

## Live extraction integrity update — 2026-11-29 23:19 JST

The original WSL PID 357 remained active. A read-only `_load_progress` replay
verified 1,643 of 6,056 manifest records, all unique train video IDs, matching
source-media identities, paths inside the attempt output, matching feature and
tensor SHA-256, finite values, and `[8,768]` shapes. The process advanced to
1,649 receipts shortly afterward. No validation features or final manifest
exist yet; Path A fit and evaluation remain pending. The active run was not
changed.

## Live extraction integrity update — 2026-11-29 23:10 JST

The existing WSL PID 357 continued the original pinned 6,056-video extraction.
A read-only `_load_progress` replay verified 1,533 receipts: all were unique
train video IDs from the frozen manifest; source-media identities matched;
feature paths remained inside the attempt output; file and tensor hashes
matched; and every tensor was finite with shape `[8,768]`. The live process
advanced to 1,542 receipts shortly afterward. The final manifest and validation
features have not been produced, so Path A training and evaluation remain
unstarted. No settings, checkpoint, corpus, or process state was changed.

Date: 2026-11-29 15:50 JST
Source branch: `codex/r2-intphys-fulltrain-stream-20261128`
Source commit before this implementation: `01ecc4447ccac4fdef770e59b9645475640a8f6d`
Scope: implement and test a bounded frozen-feature video-plus-text Decision
experiment. The full VideoPrism extraction and 8,192-update experiments have
not started.

## Frozen source cohort and quality limits

The input is the frozen Perception Test video-text MCQA cohort at
`D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-video-corpus-20261129-attempt-02`.
It contains 7,392 train questions from 1,955 video groups and 13,994 development
validation questions from 4,101 video groups; all questions for a video stay in
one split. The train and validation JSONL SHA-256 values are, respectively,
`d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1` and
`6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`.

Validation is not blind. It excludes 1,159 locally exposed video IDs but
retains 4,101 exact-ID-unexposed groups. Parent filming-script/participant
independence is unknown, all 132 normalized question templates recur in train,
three validation rows have duplicate normalized choices, and labels have not
been independently checked against the video. The same exact question and
choice set occurs across splits 432 times; 344 have at least one answer change,
which is evidence of a possible video-grounding signal, not proof that each
label is visually supported. These limits are retained in the preceding [data
quality audit](R2_PERCEPTION_MCQA_DATA_QUALITY_20261129.md) and [cohort
freeze](R2_PERCEPTION_MCQA_VIDEO_TEXT_CORPUS_20261129.md).

## Frozen representations

The CPU text feature pass completed before this implementation was committed.
It used the pinned Apache-2.0 BERT-Mini checkpoint
`google/bert_uncased_L-4_H-256_A-4@387825ce42dbb39b87911cdf8e383ee3b25184f8`,
11,170,560 parameters, checkpoint SHA-256
`01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4`. For each
question-option pair it stores the frozen `[CLS]` representation of
`question [SEP] option`, max length 128. The feature run encoded 8,011 unique
pairs rather than 64,158 repeated occurrences, on CPU in 29.336 seconds using
four threads. No label or target entered the text encoder.

External feature root:
`D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-text-features-20261129-attempt-01`.
Train features are `[7392,3,256]`, SHA-256
`1dc68f8a17061184e75716b69c89b787964cb3b31c0f82f051a822854ddbb34a`; validation
features are `[13994,3,256]`, SHA-256
`a005cf43a8781c083e52cade6bc4502327873338be5ceec2bb90cbfdffeeb977`. Both
sample ID arrays were checked against frozen corpus row order. The text feature
manifest SHA-256 is
`5ddad4bfba35bb5a7a8a6c1f1b3d020d2be0068a2b0f6de182846b78d563414d`.

The video branch is pinned to VideoPrism-B
`google/videoprism-base-f16r288@be719a406d563b66f0ac969e7c94bab8e997c81a`,
upstream source commit `c6eba0ece3dd49a24ffc44582966997a4a59f1d8`,
checkpoint SHA-256
`61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`, with
114,365,184 frozen parameters. One framewise mean-pooled `[8,768]` feature
sequence is planned per video. Source code, checkpoint, tokenizer/preprocessing
and local runtime are pinned; the full dataset acquisition is still in
progress, so no full feature result is claimed.

The extractor now has a separate `--smoke --require-gpu` mode that chooses one
video from each split, insists JAX sees a GPU, and marks its output as
smoke-only. The normal feature loader rejects that status, so the two-video
runtime check cannot be mistaken for a complete training corpus.

## Implemented readouts and fixed training protocol

`src/tiny_omni_decision/perception_video_text_readout.py` defines three controls
and two joint readouts over the frozen representations:

| Arm | Structure | Trainable parameters |
|---|---|---:|
| `text_only` | shared option-wise text scorer | 50,049 |
| `video_only` | video-only 3-way option-index position control | 116,867 |
| `pooled_video_text` | mean-pooled video and text late fusion | 182,785 |
| `lstm_dot` | bidirectional 8-frame LSTM and query-weighted temporal pooling | 282,369 |
| `lstm_cross_attention` | same temporal encoder and 4-head text-to-frame cross-attention | 348,417 |

The comparison isolates temporal sequence processing, cross-attention, and
input use against a text-only reference. The planned run is seed 17, 8,192
updates per arm across the text-only, video-only, and three joint readouts,
evaluation every 128 updates, batch 128, AdamW at 1e-3 with
1e-3 weight decay, 3% warmup then cosine decay, option permutation augmentation,
and no performance early stopping. Training-only normalization is used. The
best checkpoint is chosen by minimum mean validation NLL across reasoning
types within each arm; ties within the fixed `1e-6` margin keep the earlier
checkpoint. Candidate architecture selection is restricted to the three
video-text joint arms; text-only/video-only are controls. The final checkpoint
is stored separately. Validation rows and predictions are
saved in their frozen order. Each selected model is evaluated again after
video-group derangement; the paired bootstrap resamples whole videos, retaining
all questions from each sampled group.

After per-arm best checkpoints have been selected, a fixed unweighted mean of
the pooled, LSTM-dot, and LSTM-cross-attention raw option logits is recorded as
a secondary ensemble diagnostic. It has no temperature fitting, extra
training, or checkpoint/model-selection role. This tests the proposed
multi-output aggregation without claiming modality-specific losses or
different modalities' ground truth.

The video-only model sees only the video sequence and predicts a shuffled
option index. Because training independently permutes the options each visit,
this arm is a label-position/leakage control, not a semantic video-only
Decision model; it should remain near the uniform baseline. It is excluded from
joint candidate selection and the joint ensemble.

Current acquisition progress at 15:49 JST: PID 167408 remains active, with 612
verified receipts and 8,930,731,085 bytes written. PID 141716, the separate
IntPhys shard-4 transfer, also remains active and untouched. C: has about 7.7
GiB free and D: about 245 GiB. No GPU job has been started by this experiment;
no legacy run or artifact was stopped, edited, or overwritten.

## Losses, task scope, and limits

The admitted Perception cohort supplies one MCQA target per video-question.
The readouts therefore share one three-choice cross-entropy objective. They do
not invent separate speech, drawing, motion, or latent-prediction labels, and
they do not attach nominally different losses to duplicate targets: that would
not test distinct capabilities. The LSTM plus text-conditioned cross-attention
is the supported test of the proposed shared temporal representation and
conditional fusion on this source. A multi-output, modality-specific-loss
model remains deferred until independently sourced labels for those output
functions are admitted and their provenance/split integrity is verified.

This experiment can support only a task-specific video-plus-text MCQA claim.
It does not measure image, audio, sensor, speech/drawing/motion generation,
multimodal closed-loop learning, or the product's four-modality target. The
current validation is a development set, so model selection and later estimates
are not blind.

Before full training, a fixed-seed diagnostic renders a blinded sample of 10
validation questions per reasoning type (40 random unique video groups), plus
all three known rows with duplicate options after the same normalization used
by the corpus audit. The duplicate-option cases are supplementary annotation
ambiguity checks, not independent model-quality examples. Options are
randomized and the transformed answer key is kept in a separate file. This
checks visible label grounding without modifying corpus labels or selecting
checkpoints. The implementation and CPU tests are in
`scripts/audit_perception_mcqa_video_labels.py`. The deterministic sample has
been selected in memory, but no review packet exists yet because 22 of its 43
video groups are still downloading; the answer key has not been opened.

## Verification to date

- Focused Ruff checks passed for the new feature, readout, and training code.
- 36 focused CPU tests passed, including a two-update LSTM cross-attention
  training smoke. The smoke verified finite metrics, evaluation history,
  best and final checkpoint separation, validation prediction records, and
  JSON-safe summary metrics.
- Repository-wide `ruff check .` passed; repository-wide `pytest -q` passed on
  the current five-arm revision with 3,195 passed and 14 skipped in 72.34
  seconds. Focused tests for the video-only training and readout passed 13/13.
- No full-corpus VideoPrism features, 8,192-update training, or quality scores
  have been produced. The acquisition, feature extraction, measured full-run
  throughput/VRAM, and task-level interpretation remain pending.

## Acquisition follow-up — 2026-11-29 16:02 JST

PID 167408 remains active. The acquisition directory had 807 verified media
receipts and 12,021,963,160 total bytes at the last observation. Three
consecutive 30-second samples added 304,814,171 bytes, 151,946,112 bytes, and
150,331,372 bytes, approximately 10.2, 5.1, and 5.0 MB/s; the three-sample
mean is 6.7 MB/s. Relative to the plan's 53,647,139,465 bytes of additional
media, about 41.6 GB remain. A constant-rate estimate is about 1 hour 43
minutes, but is provisional and may vary with member sizes and disk/network
throughput. The independent IntPhys PID 141716 also remains active. At this
observation C: had about 7.4 GiB free and D: about 242 GiB. Neither process was
stopped or modified.

## Acquisition follow-up — 2026-11-29 16:27 JST

PID 167408 remains active with 1,141 verified media receipts and
17,486,727,235 bytes written. C: had about 7.4 GiB free and D: about 236 GiB.
The separate IntPhys PID 141716 also remains active and untouched. Compared
with the 16:21 observation (16,197,072,235 bytes), the six-minute average was
about 3.6 MB/s. Against the planned 53,647,139,465 additional bytes, about
36.2 GB remain; constant-rate projection is about three hours, subject to
variation. No extraction or model computation has begun.

At 16:29 JST the acquisition process was still live, with 1,162 verified
receipts and 17,858,637,675 bytes written. The increase from 16:27 was
371,910,440 bytes over two minutes (about 3.1 MB/s); this short interval is
consistent with the recent multi-minute average and does not change the
provisional estimate materially.

## Acquisition follow-up — 2026-11-29 16:35 JST

PID 167408 remains active with 1,246 verified receipts and 19,174,047,597
bytes written. Since 16:29, 1,315,409,922 bytes were added in six minutes,
about 3.65 MB/s; about 34.5 GB remain under the frozen acquisition plan, or
roughly 2h38 at that rate. C: had about 12.7 GiB free and D: about 234.3 GiB.
The IntPhys PID 141716 and existing GPU process PID 102132 also remain active;
none were stopped or changed. VideoPrism extraction has not started.

## Acquisition follow-up — 2026-11-29 16:52 JST

PID 167408 is still active with 1,529 verified receipts and 23,152,334,649
bytes written. Compared with 16:35, it added about 3.98 GB over 17 minutes
(approximately 3.9 MB/s). About 30.5 GB remain; the constant-rate estimate is
about 2 hours 10 minutes. C: had about 12.7 GiB free and D: about 229.8 GiB.
The Orbitune GPU process and IntPhys transfer both remained active; no
Perception GPU extraction or training was started.

## Acquisition follow-up — 2026-11-29 17:00 JST

PID 167408 is active with 1,649 verified receipts and 24,929,820,166 bytes
written. The eight-minute increase since 16:52 was about 1.78 GB, averaging
3.7 MB/s. About 28.7 GB remain; the constant-rate projection is about 2h10.
C: had about 12.7 GiB free and D: about 228.5 GiB. Existing GPU process
102132 and IntPhys transfer PID 141716 were active and left untouched.

## Acquisition follow-up — 2026-11-29 17:04 JST

PID 167408 remains active. Three consecutive short observations from 17:02:28
to 17:04:30 increased verified media from 25,302,943,545 to 25,701,830,015
bytes; the three interval rates averaged about 3.3 MB/s. Against the frozen
53,647,139,465-byte additional-media plan, about 27.95 GB remain, giving a
rough constant-rate estimate of 2h22. The rate and ETA are provisional. The
process, separate IntPhys transfer, existing Orbitune GPU process, and frozen
corpus/configuration remain untouched; no media integrity gate, blind label
audit, feature extraction, or training has yet run.

At 17:06 JST a read-only receipt-to-plan consistency check found 1,728
receipts (206 train, 1,522 validation), all on the pinned plan hash, with no
duplicate or unknown split/video keys and no missing receipt paths. This is
an incremental acquisition check only; it does not replace the final complete
media manifest, split-overlap, or end-to-end hash validation.

## Acquisition and audit readiness — 2026-11-29 17:13 JST

PID 167408 remains active with 1,793 verified new receipts (206 train,
1,587 validation) and 27,747,669,969 bytes. The 1,749 previously reused
training videos plus all 206 missing train videos are now present and verified;
validation acquisition is still partial. The deterministic 40-video blinded
validation audit sample was selected from the full frozen validation cohort
without using availability to choose examples. Eighteen of the then-selected
40 random-sample videos are present so far; the other 22 are all ahead of the
acquired archive-offset frontier, with none missing behind it. No label key or
model prediction was reviewed. A CPU decoder smoke on one acquired validation
video verified eight RGB frames at 720x1280. This supports beginning the
blinded label audit once its 40 selected videos are available; it does not
close full media integrity or label correctness gates.

## Audit sampling correction — 2026-11-29 17:24 JST

The 40 random, reasoning-type-stratified cases are unchanged. The packet will
also include all three validation rows previously flagged for duplicate
options under the frozen Unicode/punctuation normalization. These are marked
as supplementary ambiguity-review cases, not independent model-quality
examples; no corpus row or label is removed or rewritten. The combined fixed
sample contains 43 distinct validation videos. Focused Ruff and three CPU tests
passed after this correction. At 17:24 the acquisition process had 1,946 new
receipts (206 train, 1,740 validation), and 19/43 sample videos were available;
the other 24 were ahead of the archive-offset frontier. No review packet or
answer-key inspection had occurred.

## Data-quality audit update — 2026-11-29 17:30 JST

After adding the three supplementary duplicate-option cases, the fixed audit
has 43 cases on 43 distinct validation videos: 40 random examples (10 per
reasoning type) and all three structural edge cases. At 17:30, 21/43 videos
were available; all unavailable audit media are still ahead of the archive
frontier. Acquisition PID 167408 remains active with 2,025 new receipts (206
train, 1,819 validation) and 31,321,028,931 bytes. Full repository checks on
this change pass: Ruff; pytest 3,196 passed, 14 skipped in 95.37 seconds.
No audit packet, answer-key review, VideoPrism feature extraction, or model
training has occurred.

## Acquisition follow-up — 2026-11-29 17:56 JST

Perception acquisition PID 167408 remains active with 2,456 new receipts
(206 train, 2,250 validation) and 37,303,074,557 bytes. Including 1,749
previously verified reused training videos, all 1,955 train media are ready.
The fixed 43-case audit sample has 26 available media files and 17 ahead of
the archive-offset frontier (52.11 GB, with the next selected video at
57.92 GB); none of the remaining selected media was missing behind the
frontier. The full acquisition manifest is not yet available. The separate
IntPhys shard-4 process PID 141716 is active at 16,082,010,112 / 37,379,611,745
bytes (43.02%). Neither transfer was changed, and no VideoPrism GPU smoke,
full feature extraction, audit packet, or model training has run.

## Feature extraction progress — 2026-11-29 21:21 JST

Read-only observation found WSL PID 357 still active after 1h19m, with 602
progress receipts and 602 `.npy` feature files from the pinned 6,056-video
manifest. The final feature manifest is pending. All completed records are
training videos; validation feature extraction has not begun. The latest GPU
query showed 16,105/16,384 MiB allocated. Three 30-second samples earlier in
the session each added four receipts; the rate since the 21:02 integrity
replay was about 7.8 videos/minute. Constant-rate projection is about 12 hours
for the remaining records, only a rough estimate. Features added since the
last `_load_progress` replay are not yet individually revalidated. No fitting
or validation scoring has started.

The proposed multi-output architecture remains data-gated. Path A compares
pooled fusion, temporal LSTM with dot attention, and temporal LSTM with
text-conditioned cross-attention, alongside text-only, video-only control,
and an equal-logit ensemble. The current corpus provides one three-choice
decision target per question; it cannot support separate speech, drawing, or
motion losses without aligned, verified labels for those outputs. No such
targets are synthesized from the MCQA answer.

## Incremental cache integrity — 2026-11-29 21:31 JST

With the extractor still active as WSL PID 357, a CPU-only replay of
`_load_progress` validated all 647 receipts present at replay time against the
frozen 6,056-record manifest. Every key was expected and unique; source media
hashes matched; feature files remained under the attempt directory and
matched their file hashes; all tensors were finite `[8,768]` arrays matching
their recorded tensor hashes. The live process advanced to 653 receipts and
653 files after validation. A separate count confirmed all 653 are train
records. This is an incremental prefix check, not final cache validation.

The frozen train/validation row schema has `video_id` and `source_video_id`
but no participant, filming-script/scenario, or variation-group identifiers.
The split prevents same-video leakage, but group independence at those higher
levels remains unknown pending upstream metadata verification.

## Extraction timing profile — 2026-11-29 21:39 JST

The receipt timing fields for the first 707 videos show mean decode time
3.324 s, preprocess time 0.016 s, and synchronized model forward time 4.532 s.
For the most recent 100 receipts, means were 3.664 s, 0.015 s, and 4.911 s,
respectively (decode p90 7.08 s; forward p90 6.95 s). The extraction loop
invokes the encoder once per video with eight frames. These measurements point
to decode and encoder forward as the dominant per-video costs; preprocessing
is negligible. The active process was still PID 357 with 709 receipts/files
at 21:39; a GPU query shortly afterward showed 16,105/16,384 MiB allocated
and 71% utilization. No throughput optimization or setting change was
applied to the active run. A separate future attempt would need to test safe
batching or decode parallelism against feature-value equivalence and the
local VRAM limit.

## Incremental cache integrity — 2026-11-29 21:45 JST

The GPU-hidden CPU replay of `_load_progress` validated all 742 receipts
present at replay time against the pinned 6,056-record manifest. It confirmed
unique expected split/video keys; matching source media hashes; feature paths
under the attempt directory; matching file and tensor hashes; and finite
`[8,768]` arrays. The extractor remained WSL PID 357 and advanced to 748
receipts/files by the end of this check; a separate split count confirmed
every current receipt is train. This remains an incremental cache check, not
the final whole-manifest gate.

## Full media-path preflight — 2026-11-29 21:49 JST

An independent CPU-only scan of all 6,056 frozen feature-manifest records
checked that each media path is absolute, exists, and has the recorded byte
size. Results: 0 missing/nonabsolute paths, 0 size mismatches, 0 train/validation
video-ID overlap, and 0 cross-split media-hash overlap. This is a path/size and
manifest-identity check; it did not hash every media payload. During extraction
each media SHA is verified immediately before decode. WSL PID 357 remained
active with 779 receipts/files and no final feature manifest after the scan.

## Extraction status — 2026-11-29 22:22 JST

Read-only checks found WSL PID 357 still executing the original pinned
VideoPrism-B command, now with 1,007 progress receipts out of 6,056. All
completed receipts are train split. The newest progress file timestamp was
22:22 JST; features after the earlier 742-record integrity replay have not
been individually revalidated. The final cache manifest is still absent.
GPU memory was 16,105/16,384 MiB (about 21% utilization at the sample). At the
observed average rate since launch, the remaining extraction is on the order
of 12 hours; this is a rough projection, not an ETA guarantee. Do not start a
second GPU workload while this process occupies nearly all VRAM. Path A fit,
validation scoring, and candidate comparison remain unstarted.

## Cache integrity replay — 2026-11-29 22:53 JST

Using the same WSL Python environment as the extractor, a CPU-only replay of
`_load_progress` validated all 1,338 receipts present during replay against
the pinned 6,056-video manifest. The replay checked expected unique split/video
keys, source media identities, feature paths inside the attempt directory,
feature-file and tensor SHA-256 values, finite values, and exact `[8,768]`
shape. The live process advanced to 1,349 receipts afterward; no full-cache
validation or final manifest exists yet. At the latest sample PID 357 remained
active, and GPU memory was 16,129/16,384 MiB. Path A training and evaluation
remain pending.

## Short throughput sample — 2026-11-29 22:58 JST

Read-only receipt counts were 1,387 at 22:56:15, 1,399 at 22:57:11, 1,405
at 22:57:41, and 1,410 at 22:58:08 JST. The three windows advanced by 12, 6,
and 5 receipts; the combined 113-second rate is 12.2 videos/minute. The
observation is deliberately too short for a dependable completion estimate.
PID 357 remains on the original pinned command, with GPU memory at about
16.1/16.4 GiB. No active run parameters were changed.

## Cache integrity replay — 2026-11-29 23:02 JST

A second CPU-only `_load_progress` replay in the extractor's WSL environment
validated 1,447 receipts against the full 6,056-record manifest. It checked
unique expected split/video keys, source media identities, output-contained
feature paths, feature-file and tensor hashes, finite values, and `[8,768]`
shape. All 1,447 verified records were train. The live process advanced to
1,453 receipts afterward; the complete cache and final manifest are pending.
PID 357 remains active with about 16.1/16.4 GiB VRAM allocated. No settings,
features, or run metadata were changed by the replay.

## Cache integrity replay — 2026-11-29 23:05 JST

An incremental replay validated 1,483 receipts against the pinned manifest
using `_load_progress` in the extractor's WSL environment. All entries matched
unique expected train video IDs and media hashes; their output paths remained
inside the attempt directory and their feature-file/tensor hashes, finite
values, and `[8,768]` shapes passed. The live extractor advanced to 1,489
receipts afterward. Complete cache validation and finalization remain pending.

## Extraction status and throughput — 2026-11-30 03:05 JST

The pinned WSL PID 357 remains active on the original VideoPrism-B extraction
command. The progress log contains 3,752 of 6,056 video receipts: all 1,955
train videos and 1,797 validation videos; the final feature manifest is absent.
At the 3,749-receipt timing sample, mean decode/preprocess/`forward_seconds`
were 3.138/0.015/3.189 seconds per video (median 2.658/0.014/2.920; p90
5.782/0.018/5.715). Code review confirms that `forward_seconds` begins before
the encoder call and ends after synchronized result retrieval, pooling,
feature validation, NPY save/flush/fsync/rename, and feature file/tensor hash
calculation. It is therefore a post-decode pipeline interval, not pure GPU
forward time. A GPU snapshot showed 16,065/16,384 MiB device-wide usage and
0% instantaneous utilization; `nvidia-smi` returned `[Not Found]` / `[N/A]`
for PID 357, so per-process VRAM attribution is unknown. The D: volume had
about 176 GiB free. No process, data, configuration, or output was changed.
Do not overlap GPU training with this extraction. The whole-cache integrity
replay, final manifest, and Path A comparisons remain pending.

## Timing-field interpretation correction — 2026-11-30

This correction applies to the historical receipt field named
`forward_seconds` in this extractor: it includes synchronized encoder
execution **and** pooling, validation, feature persistence/sync/rename, and
feature hashing. Previous descriptions of this field as model-forward time
should not be interpreted as isolated accelerator latency. Device-wide VRAM
snapshots also do not identify memory owned by a process; the WSL
`nvidia-smi --query-compute-apps` response for PID 357 reported `[N/A]`.

The current run remains slow-but-progressing, so no live change is justified.
For a future, separate attempt, first add phase timing, then test one
host-only decoder prefetch worker with a one-video queue while retaining the
same frame indices, batch-one JAX execution, and atomic feature writes. Accept
it only if decoded RGB frames, feature tensor/file hashes, and record order
match the reference path.
