# R2 Shared temporal multi-loss pilot — 2026-11-30

## Status and scope

Completed three matched frozen-feature arms on the local RTX 3080 Laptop: Decision-only, Decision+Action, and Decision+next-feature prediction. The test is a narrow, development-only Perception Test video/text task. It tests whether distinct output losses specialize a shared temporal representation; it does not test speech, drawing, sensor fusion, physical action control, or the complete Omni product. No product checkpoint was promoted. No test or sealed-audit data was loaded.

The validation selector chose Decision+Action, but its advantage over Decision-only is negligible and mixed across metrics. The action head learned its annotated-frame classification task relative to a train-only class-prior baseline. The future-feature head did worse than simply carrying the current feature forward. The three arms overfit heavily after 256 updates. These results favor improving task labels and temporal coverage before adding more branches or sweeping encoder families.

## Provenance and frozen data

- Repository worktree: `C:\CodexWorktrees\r2-intphys-fulltrain-stream-20261128`.
- Branch/source commit: `codex/r2-intphys-fulltrain-stream-20261128` / `31e735fc1d33770df5b3c9d2bac7c65dc7ccf7aa`.
- Dataset: Perception Test, source revision `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`; non-code source materials are identified upstream as CC BY 4.0.
- Frozen MCQA corpus: train 7,392 questions / 1,955 videos, SHA-256 `d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1`; development validation 13,994 raw questions / 4,101 videos, SHA-256 `6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`. Three duplicate-choice rows were excluded by the fixed eligibility rule, leaving 13,991 scored rows. Train/validation video and media identities are disjoint.
- Video features: frozen `google/videoprism-base-f16r288` at `be719a406d563b66f0ac969e7c94bab8e997c81a`; checkpoint SHA-256 `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`. Complete 6,056-record manifest SHA-256 `191194080b8cd82cb81fd2c8e4d93d141553714bf9f200c0249eaecb9c9900ba`.
- Text feature manifest SHA-256 `5ddad4bfba35bb5a7a8a6c1f1b3d020d2be0068a2b0f6de182846b78d563414d`.
- Action train/validation archive SHA-256: `9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78` / `eeefeb43955b1850b5e521ad774fe66675baac0a2a06617bd83ffbe43aaf03d7`. Decompressed validation annotation SHA-256: `05445b4a14a0d893017ffa2bf8ba530eb8874f27c6031ea45642818878a861e9`.
- The effective-config SHA-256 is `6f76634e223ee60301123d7e69ed891ddb1cd259d7f6868bc68fd34a4782f150`; the runner SHA-256 is `8c799af6974fdf5e6395943d2d8a1d40e643ee60e8fc1f5caaca2ecc956f5c26`.
- The preflight loaded and validated all 6,056 frozen features and the pinned annotation archives on CPU. It found 7,392/13,991 eligible decision rows, 1,955/4,101 unique videos, and zero video overlap. No source corpus, feature, model or checkpoint was changed.

The validation set is **development data, not blind**. All 132 normalized question templates occur in train and validation; 432 exact normalized question-plus-option sets recur, and 344 have different labels across videos. Parent participant/script identities are unknown. A 42-case visual review found 5 clear, 3 probable, 32 uncertain and 2 invalid duplicate-choice cases; that review is too small to estimate corpus label accuracy. Reasoning support is skewed: train descriptive/explanatory/predictive/counterfactual = 6,144/852/247/149; scored validation = 11,502/1,882/317/290. Reported metrics are therefore source- and split-specific, not broad Decision quality.

## Auxiliary-label quality and coverage

The action labels are temporal localization annotations, not speech, drawing, robot commands, task success, or general motor competence.

- Train: 12,500 intervals across 1,906/1,955 videos; the fixed eight-frame sampling intersects 7,168 intervals and labels 8,961 sampled frames. Unobserved frames are masked rather than treated as negatives.
- Validation: 26,061 intervals across 3,976/4,101 videos; sampling intersects 15,162 intervals and labels 18,607 frames across 3,947 videos. Four validation-only labels are outside the train-derived 60-class vocabulary and are ignored/reported.
- Action class support is long-tailed: validation labeled-frame support ranges from 3 to 2,390 per train-vocabulary class (median 108). The annotations passed structural interval and timestamp checks, but were not independently relabeled. Interval coverage and semantic correctness are separate questions.

## Matched experiment

All three arms used seed 17, the same frozen features and decision IDs, option-order augmentation with remapped targets, AdamW, LR `0.001`, weight decay `0.001`, cosine schedule with 3% warmup, 128-update evaluation intervals, and 8,192 updates per arm. Checkpoint selection minimized macro mean per-reasoning-type validation MCQA NLL (`min_delta=1e-6`). No early stopping was used: all arms reached 8,192 updates and retained separate best and final weights.

### Data exposure and the actual bottleneck

The MCQA batch size is 128, but each epoch's last batch is partial. The saved
history records 32,640 question presentations and all 7,392 unique training
rows consumed by selected step 256 (4.42 passes over the fixed rows). By step
8,192 it records 1,044,064 presentations over those same 7,392 unique rows
(141.24 passes; 1,036,672 presentations beyond first coverage). The official
train portion in this frozen source contains only 1,955 videos. Therefore the
late-run sample volume is overwhelmingly repeated exposure, not new training
coverage. Every arm had already cycled through the complete finite MCQA corpus
multiple times by its best checkpoint. This is direct evidence that simply
adding more updates on this corpus cannot supply the missing unique examples;
the next quality experiment needs a separate, rights-cleared source or new
independently labeled scenes. It does not prove that more data alone will fix
the task or that the architecture is sufficient.

The auxiliary sampler likewise presented 16,200 action rows by selected step
256 and 518,009 by step 8,192 in the two auxiliary arms; it had sampled all
1,897 videos with labeled sampled frames by step 256. These are row/video
presentations, not independent recordings or newly verified labels. Full
per-step counters are retained in each external `training-history.jsonl`.

The scorer has a shared video projection + causal LSTM, a text-conditioned cross-attention Decision readout, a frame-level action classifier, and a next-feature regressor. It has 488,253 trainable readout parameters; pretrained encoders are represented by cached features and were not trained or included in this parameter count. All arms selected step 256. Initial shared-LSTM gradient cosine was -0.0149 for Decision/Action and +0.0254 for Decision/next-feature. These are first-batch diagnostics only; they do not establish that gradients never conflict later.

## Selected-checkpoint Decision results

| Arm (selected step 256) | Overall Accuracy | NLL | Brier | ECE-10 | Macro reasoning Accuracy | Macro NLL | Macro Brier | Macro ECE-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision-only | 59.47% | 0.8729 | 0.5082 | 0.0866 | 55.94% | 0.9245 | 0.5446 | 0.0685 |
| Decision+Action | 59.77% | 0.8622 | 0.5074 | 0.0828 | 55.70% | 0.9241 | 0.5468 | 0.0678 |
| Decision+next-feature | 59.58% | 0.8646 | 0.5070 | 0.0884 | 56.01% | 0.9266 | 0.5467 | 0.0731 |

Decision+Action was selected by the fixed selector because its macro NLL was 0.00046 lower than Decision-only. Its overall Accuracy rose 0.293 percentage points, but macro Accuracy fell 0.239 points and macro Brier worsened 0.00221. A paired bootstrap over 4,101 video groups (2,000 resamples, seed 17017) gives an overall Accuracy delta interval of [-0.106, +0.695] percentage points, including zero. Decision+next-feature changed overall Accuracy by +0.107 points (interval [-0.283, +0.506]), while macro NLL worsened by 0.00206. Neither auxiliary loss establishes a Decision-quality gain.

Reasoning-type Accuracy/NLL at the selected checkpoints:

| Arm | Descriptive | Explanatory | Predictive | Counterfactual |
|---|---:|---:|---:|---:|
| Decision-only | 60.63% / 0.8445 | 54.09% / 1.0335 | 47.32% / 0.9692 | 61.72% / 0.8510 |
| Decision+Action | 60.97% / 0.8299 | 54.46% / 1.0430 | 46.69% / 0.9637 | 60.69% / 0.8596 |
| Decision+next-feature | 60.65% / 0.8318 | 54.89% / 1.0489 | 45.74% / 0.9758 | 62.76% / 0.8499 |

The small per-type movements go in different directions; the minority predictive set has only 317 questions and the counterfactual set 290.

## Learning curves and overfitting

`rolling_train_CE` is sampled-batch loss, not a fixed-example generalization gap.

| Arm | Macro NLL @512 | @1,024 | @2,048 | @4,096 | @8,192 | Rolling train CE @8,192 |
|---|---:|---:|---:|---:|---:|---:|
| Decision-only | 1.1645 | 2.6530 | 4.4361 | 5.9070 | 7.1206 | 0.01040 |
| Decision+Action | 1.2196 | 2.7763 | 4.4372 | 5.9532 | 6.8592 | 0.00893 |
| Decision+next-feature | 1.1435 | 2.6702 | 4.6315 | 5.7443 | 7.3060 | 0.00871 |

Validation NLL began rising sharply after step 256 while sampled training CE continued toward zero. This is strong overfitting on this cohort. The 8,192-step budget completed as planned; later checkpoints were not substituted for the best checkpoint.

## Did the auxiliary objectives learn their own targets?

**Action:** Only the Decision+Action arm trained the action head; action metrics for the other arms are random/untrained-head outputs and are not valid action baselines. At the Decision-selected checkpoint, frame-weighted action Accuracy against any annotated class was 29.59%, soft-target NLL 2.753, Brier 0.8132, and ECE-10 0.0566 on 18,607 frames. A train-only frame-label prior (majority class 48, probability 11.58%) scored 12.84%, NLL 3.331, Brier 0.9131, and ECE-10 0.0127. On equal-weight per-video metrics, the learned head minus train-prior differences were +0.160 Accuracy (95% video-bootstrap interval [+0.148,+0.173]), -0.556 NLL ([-0.586,-0.527]) and -0.094 Brier ([-0.101,-0.088]); 3,947 validation videos, 2,000 resamples, seed 17017. Calibration by ECE worsened, and the interval does not repair source-label uncertainty. This supports learning the narrow annotated-frame class task, not the product action objective.

**Next feature:** Only the Decision+next-feature arm trained this head. Its best Decision checkpoint reached mean cosine 0.62469 on 27,629 validation transitions from 3,947 videos. A hash-verified persistence baseline that predicts the current normalized feature again for the next frame reached 0.68140. The trained model minus persistence difference is -0.05670; paired video bootstrap 95% interval [-0.05927,-0.05412] (2,000 resamples, seed 17017). The checkpoint was chosen on Decision NLL, not next-feature score; this remains a development diagnostic. The measured predictor did not beat the no-learning temporal carry-forward baseline.

## Cost, artifacts and integrity

- Hardware/runtime: NVIDIA GeForce RTX 3080 Laptop GPU, Python 3.11.9, PyTorch 2.6.0+cu124, CUDA 12.4. The runner emitted a Windows allocator warning (`expandable_segments not supported`) but completed.
- Started 2026-11-29 23:57:19 UTC; finished 2026-11-30 00:03:38 UTC (JST 08:57:19–09:03:38). Three arm fit/evaluation times sum to 376.91 seconds. Peak PyTorch allocation was 384,707,584 / 385,330,688 / 386,422,784 bytes. The cooperative guard separately reserved 2,466 MiB; these are different measurements.
- Command: `python -u -m scripts.run_with_hotgpu_guard --max-wait-seconds 3600 --allow-idle-chatgpt-ondevice-service -- python -u -m scripts.train_perception_shared_multitask --corpus-root D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-video-corpus-20261129-attempt-02 --text-feature-root D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-text-features-20261129-attempt-01 --video-feature-manifest D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-video-wslgpu-features-20261129-attempt-01\feature-manifest.json --train-all-annotations D:\CodexArtifacts\pretrained-reuse-r2\perception-test-source-screen-20261111\train_annotations.zip --validation-all-annotations D:\CodexArtifacts\pretrained-reuse-r2\perception-test-source-screen-20261111\valid_annotations.zip --output D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-shared-latent-20261130-attempt-01 --source-commit 31e735fc1d33770df5b3c9d2bac7c65dc7ccf7aa --device cuda --threads 4 --total-updates 8192 --eval-interval 128`.
- New output only: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-shared-latent-20261130-attempt-01` (101,672,848 bytes; outside Git). It contains effective config, run metadata, full per-evaluation curves, validation predictions, and best/final checkpoints. `summary.json` SHA-256 `090087b0fbcd285c93140ade7234e56b3caa52d51159df51658da24dc2b710fc`; config SHA-256 `6f76634e223ee60301123d7e69ed891ddb1cd259d7f6868bc68fd34a4782f150`.
- Per-arm `training-history.jsonl` SHA-256s, in order Decision-only / Decision+Action / Decision+next-feature: `31bc78a27aaf26bde15bc3280b8da884d792704ff44a393589c0839810c4d768`, `f97a61df70301142182846c9004978b834181779b67dbb7ad3dcd77630137746`, `a4bb4893e22b94aed9ba0edee21cba55be015544e6535d4dc7018c53b4db7688`. These histories are the primary source for cumulative example-presentation counts.
- Best/final checkpoint SHA-256s: Decision-only `42b7385a1453f9f9e6074f595bfef519b7b240f4b698aecf537232a6b141b35a` / `e17d2eed02444774fe690a77caf0282acc54038e2a8e47d0a52e3f4699410596`; Decision+Action `5a6c4cdb8388ab0448d68ed9ba07c8e594d64ecae6979c6db625d0f52a6bd1c9` / `cc81fa9d6b938d12ca1d4b47c47664026e740cebdfeeae74a24f9066b15a2c71`; Decision+next-feature `5e03f771b32cc15f0e324cc26f978b90b5852150a7e3c1397bbb205f5f6f8783` / `c090dfea5e910a19f55429ccb365437691808abc378f2d003f056b523a306276`.
- Orbitune yielded cooperatively for the guarded run and restarted later under its own idle supervisor after the reservation was released. No process was force-stopped and its saved work was not edited.

## Decision and next data work

Do not promote any arm or add a generic ensemble. These output spaces (three-option Decision logits, action classes, and continuous future features) are not directly ensemble-compatible. The existing equal-logit mean of three Decision readouts in the Path A report also did not beat its cross-attention arm on macro validation NLL.

The cross-attention in this pilot is a text-option query over a video-only LSTM state sequence; it is not audio-video mutual attention. Adding the auxiliary heads did not fix exposed templates, ambiguous labels, sparse action coverage, unknown parent-scene independence, or the weak predictive/counterfactual sample counts. A broad BERT sweep would not address those data failures.

Next: keep this run as a negative/mixed development result. Prioritize a rights-cleared, source/scene-grouped task with adjudicated labels, enough independent predictive/counterfactual examples, and denser aligned temporal supervision before another model comparison. Do not reuse this validation for further checkpoint or loss-weight tuning; do not open sealed data. Any later result must remain task-specific and include source/scene bootstrap uncertainty. R2 product-quality remains open; R3/R4/R6/R7/R8 have not passed, and R5 has partial cache coverage with its state-predictor gate still open.
