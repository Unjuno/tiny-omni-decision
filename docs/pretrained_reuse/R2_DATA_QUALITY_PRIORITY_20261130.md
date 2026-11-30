# R2 data-quality priority review — 2026-11-30

## Decision

Put label validity, independent-group coverage, and input necessity ahead of
larger BERT towers, more training steps, or additional fusion layers. Recent
cross-branch work shows that the strongest remaining blockers are data/task
gates. Do not start another fit on a previously exposed validation set.

This is a read-only reconciliation of existing repository records and their
local response templates. It does not promote a dataset or model, access a
sealed audit, or authorize model training.

## Evidence checked

- The latest observed draft roadmap is `583853d6` on
  `docs/pretrained-reuse-roadmap-20261010`. Its R2 protocol requires source and
  content grouping, label review, matched unimodal controls, and separate
  task-specific metrics before architecture expansion.
- The latest VizWiz branch is `daa86435` on
  `codex/r2-vizwiz-answerability-20261129`. Its publisher-train-only Path A
  diagnostic used 20,102 unique image assets and 10,571 exact question strings.
  The frozen group split has 15,392 train and 5,131 internal-validation rows,
  with zero exact question/image overlap. Row-uniform image+question scoring
  reached 79.85% validation accuracy (75.27% equal-question-group accuracy),
  versus 73.05% for the zero-image control and 65.82% with shuffled images.
  The paired-minus-zero-image accuracy difference was +6.83 points (95% group
  bootstrap interval +4.94 to +8.74). Because the same validation selected the
  checkpoint, these remain development diagnostics, not blind quality claims.
- The same VizWiz records show a clear label-quality risk: the unanswerable
  class has 49 train conflicts and 437 exact ties; its paired model accuracy
  is 45.6%. The train-only 60-card visual-observability packet remains blank.
  Local `responses.csv` has 60 rows, zero completed judgment rows, and
  SHA-256 `8EF4D6638073E003759CA94A996671413B4DE88CADFCF460D907D1486D24CB45`
  (checked 2026-11-30). The private key was not opened.
- The latest Physion++ review record is on `codex/r2-intphys-fulltrain-stream-20261128`
  at `9b8e84d3`. Its designated train-only review template contains 75 rows
  and zero completed judgments; the SHA-256 remains
  `D0B4BC70021DDD84C31FAD121CCC5D0DB9EFD3B05B4BE18DD6AF1CB409C80C59`.
  A separate 75-row attempt-01 file is not a second reviewer response.
  Therefore the required two-reviewer observability gate remains open, and
  Physion++ is not cleared for another fit.
- A newer local Physion++ train-only rendering-cue screen was found in
  `C:\\CodexArtifacts\\pretrained-reuse-r2-local\\` during this refresh. It
  compares 75 matched pairs across 10 scenarios, drawn from 652 train rows,
  using 32 sampled frames per clip. Its inference field is
  `descriptive_only_no_p_values_or_blind_quality_claims`; it does not test
  whether the task label is actually observable to a person or model. Attempts
  01 and 02 use the same pair manifest and have byte-identical
  `pair-deltas.jsonl` (SHA-256
  `7052FFD5A580DBB3D8CD7EE42B74AE739C7DBB07E43157D0A3CD5CC865894BD8`). Their
  audit JSON differs only in the recorded script hash, so they are not
  independent samples or replications. A local attempt-03 review template has
  75 rows and zero judgments; its SHA-256 matches the 75-row attempt-02
  template, `D0B4BC70021DDD84C31FAD121CCC5D0DB9EFD3B05B4BE18DD6AF1CB409C80C59`.
  Train manifest SHA-256 is
  `0DE1BBBB1CC54000936C1771EA54E375C214FEDDA36734536F31A44C4F64932B`; pair
  manifest SHA-256 is
  `A22FA791B05559DEA1E2DCEDD91DAC687DB07E48B9965B6A8FC82D955FEB17293`.
  The attempt-01/02 script hashes are
  `CF955F48B584D10C3F04CDA7FED7EAFDD76C56E031B30C99BCB996655B0B8CE5` and
  `55E0169856FB55892E465A5D0522BBBFD948EE004C06943E3C2CA99977B17BCA5`.
  Keep the blinded observability gate closed; do not fit on this basis.
- X-Capture has a useful matched Path A coverage comparison on
  `codex/r2-xcapture-data-quality-20261128`. Increasing training coverage from
  two to four unique capture points per object changed no other declared fit
  condition. On the same 100-way object-disjoint development validation,
  macro Accuracy moved from 2.14% to 2.40% (difference +0.26 points, object
  bootstrap 95% interval −0.28 to +0.81), while NLL improved from 4.6462 to
  4.4945 and Brier from 0.99210 to 0.98779. Both fits selected step 20 and
  overfit thereafter. This is evidence that more within-object variation can
  improve probability quality, but it did not make unseen-object retrieval
  useful. The target is identity retrieval, not a semantic object decision;
  the authors' archive contains no semantic-label table. Do not add steps or
  change the fusion model on this exposed validation.
- The newest official RoboCasa docs describe 2,200+ hours across human and
  synthetic demonstrations, with video, proprioception, actions, and language
  in a LeRobot schema. The code README states CC BY 4.0 for assets and data.
  Its composite-task annotations are derived from privileged simulator state;
  the official leaderboard expressly prohibits using those annotations for
  leaderboard training and permits only unaltered `pretrain_human300`. This is
  a plausible, separate robot-control task source, not evidence for generic
  typed-option QA. No RoboCasa payload was fetched or admitted.
- The latest HiFi-UMI audit (`1067bc28`) checked all 398 episode/task tables:
  482,060 episodes, 192,297,515 frame rows, one train-only split, and no
  scene/session/person group key. The full release is 14.59 TiB and its target
  is continuous action. It remains inadmissible for a held-out Decision fit.
- The EgoViz shared-world-state pilot (`583853d6`) is directly relevant to the
  proposed multi-branch/shared-latent design, but it is not an architecture
  verdict because its task labels and feature provenance are not yet suitable
  for a quality claim. On 677 source-train pairs with 48 capture-session
  groups, a fixed logit ensemble of late fusion and cross-attention reached
  41.06% four-choice Accuracy, but NLL 2.733 and Brier 0.922 were worse than
  uniform prediction (NLL 1.386, Brier 0.750). Cross-attention alone was below
  late fusion; adding future-IMU MSE did not consistently improve the decision
  or prediction baselines. The activity labels were model-generated, session
  independence is unverified, and exact pretrained feature-encoder revisions
  are unrecoverable. The exposed 307-row development split was not scored.
  Preserve this as a negative engineering diagnostic only: it neither
  validates multi-head training nor disproves it on a trusted task.
- MELD is a structurally relevant audio/video/text dialogue dataset (the
  publisher describes roughly 13,000 utterances from *Friends*, with emotion
  and sentiment labels), but it is **not admitted** for this product-directed
  path. The official project page and repository identify the source TV show
  and link the media archive, while the repository's GPL-3.0 label does not
  establish rights to the underlying broadcast footage. No media-specific
  grant was found in the official source pages reviewed. Its emotion labels
  are also subjective targets that would need a task-specific reliability
  audit, and any split would need episode/scene grouping rather than assuming
  dialogue IDs guarantee source independence. No archive, annotations, or
  clips were fetched. Reconsider only if the rights holder supplies compatible
  media terms and the source-group/label audits pass.
- A follow-up CPU-only audit of the existing Clotho-AQA TRAIN eligible pool
  found 3,422 questions over 856 audio assets and 564 uploader groups. Of
  these, 1,429 (41.8%) have 2:1 human-vote disagreement; all remain included
  under the frozen majority-vote rule. Uploader group size is highly skewed
  (4/4/68 min/median/max rows), so rows are not independent. There are 2,824
  normalized question templates; 273 repeat across multiple clips and one
  appears on 37 clips. This is not media leakage by itself, but makes
  question-only and source-clustered controls essential. Publisher validation
  remains exposed and underpowered at 59 uploader groups. Clotho is only a
  narrow audio-question dataset, not broad audio or Omni Decision evidence.
  See [`R2_CLOTHO_AQA_TRAIN_LABEL_QUALITY_20261130.md`](R2_CLOTHO_AQA_TRAIN_LABEL_QUALITY_20261130.md).
- A no-fit follow-up evaluated the already saved epoch-24 checkpoints on the
  same five uploader-group folds without per-fold best-epoch selection. On
  these previously used TRAIN rows, majority-target NLL/ECE were 0.7754/0.1645
  and soft-vote NLL/ECE were 0.6376/0.0983, both worse than the same-fold
  best-selected table; Accuracy remained similar. This is consistent with
  optimistic same-fold checkpoint selection, but is not a fresh holdout or a
  clean estimate of generalization. No GPU, publisher validation/test,
  calibration, or sealed audit was used. See
  [`R2_CLOTHO_FIXED_EPOCH_TRAIN_FOLD_AUDIT_20261130.md`](R2_CLOTHO_FIXED_EPOCH_TRAIN_FOLD_AUDIT_20261130.md).
- A separate FSD50K annotation-presence experiment on
  `codex/fsd50k-budget-resume-20261116` at `9681c00a` is a useful warning about
  task semantics and class balance. Its four-label macro Accuracy is 95.32%,
  but balanced Accuracy is 85.19%, and the always-negative baseline already
  reaches 89.33% macro Accuracy (50% balanced Accuracy); the 72.54% macro
  positive recall misses 39.51% of Vehicle positives. The
  negative label means “not annotated,” not verified acoustic absence, and the
  same validation selected epoch 12. Treat this as a narrow annotation-index
  classifier, not sound-presence quality or independent confirmation. Keep the
  data pipeline/results intact; any future audio task must audit label
  observability, prevalence, balanced metrics and uploader-group uncertainty
  before interpreting an apparently high Accuracy. See the
  [fixed report at its source commit](https://github.com/Unjuno/tiny-omni-decision/blob/9681c00a47ff58b66dc46788cfbe06164c71195e/docs/pretrained_reuse/R2_FSD50K_ANNOTATION_DECISION_RESULTS_20261116.md).
- Pinned RoboCasa365 code/data metadata at `e1e5355827e76b937255d252d053017e9a225bbd`
  shows a stronger prospective video + proprioception + instruction source:
  its README states CC BY 4.0 for assets/datasets, and the registry supports
  human pretraining and target-human sets. The overview describes target
  kitchens distinct from pretraining. The LeRobot conversion preserves camera,
  state/action, and per-episode metadata. However, actual archive hashes,
  scene-key coverage, task counts, and a valid supplied-option target remain
  unverified; its subtask labels come from privileged simulator state and are
  prohibited for leaderboard training. Keep this as `CANDIDATE_NOT_ADMITTED`
  pending manifest-only preflight; no archive was fetched. See
  [`R2_ROBOCASA_HUMAN_DEMO_DATA_SCREEN_20261130.md`](R2_ROBOCASA_HUMAN_DEMO_DATA_SCREEN_20261130.md).
- The official 365 Sound Actions v2 source is now checksum- and vote-audited
  from metadata only. It has 365 audio/video clips from one recordist, 31
  three-way disagreements, publisher free-marginal kappa 0.46, and prior
  published model selection on the full public set. Official media Range
  probes returned 403. Keep it as a narrow development candidate, not a fresh
  AV quality gate; no alternate download path or model run is justified. See
  [`R2_SOUNDACTIONS_V2_SOURCE_PREFLIGHT_20261130.md`](R2_SOUNDACTIONS_V2_SOURCE_PREFLIGHT_20261130.md).

## Data-first next gate

1. Resolve one blinded observability review for the existing VizWiz training
   packet before interpreting its unanswerable-class ceiling. Keep every
   example and existing label; the review is for diagnosis, not selective
   deletion or validation tuning.
2. Resolve the two-reviewer Physion++ train-only review if that source is to be
   used. Do not infer answerability from the existing model's errors.
3. Do not use BERT as a substitute for weak visual/audio/tactile labels. Its
   plausible role is a separate text task or question encoder; compare it only
   on a new, admitted split with the same scorer and frozen task contract.
4. For the next new fit, select a task only after fixing its operational
   decision, candidate set, label rule, independent group key, and allowed
   source revisions. Freeze train/validation/sealed splits before feature
   extraction or model selection.
5. Predeclare text-only, each relevant modality-only, joint, missing-input,
   and shuffled-input controls. Report row and independent-group metrics,
   label ambiguity, accuracy, macro-F1, NLL, Brier, ECE, and abstention.
6. Only after those gates pass, compare BERT-family encoders or fusion
   architectures on the same frozen data. Larger encoders cannot fix noisy
   labels, invalid grouping, or an answer that is not observable in the input.
7. Treat separate output heads/losses and their ensembles as hypotheses, not as
   automatic representation diversity. Before fitting them, verify that each
   target is measured from its claimed input, group splits reflect independent
   sources, and every loss has a meaningful fixed baseline. Measure calibration
   and modality-necessity controls, not Accuracy alone.
8. For Clotho-AQA, retain all frozen majority-label examples, report human
   disagreement strata, and group splits and intervals by uploader/source. Do
   not filter disagreements or retune on its exposed publisher validation.
9. For RoboCasa, do not fit from documentation counts alone. First verify
   pinned archive hashes, actual scene-group coverage and an explicit action
   or stage option contract on complete episodes; keep subtask-state labels
   distinct from human action targets.

## Execution and preservation status

- Inspected the current primary worktree without editing it; its pre-existing
  changes remain untouched.
- Created this report on isolated branch `codex/r2-data-quality-priority-20261130`
  based on the latest observed roadmap commit. Legacy branches, PRs, data,
  checkpoints, and runs were not modified.
- At 2026-11-30 13:13 JST, the RTX 3080 reported 8,264/16,384 MiB used and
  28% utilization. GPU-visible Python PID `155620` was an Orbitune
  `compound_cfe_train.py` run. It was left untouched; no Tiny Omni GPU work was
  started.
- Rechecked at 2026-11-30 13:30 JST: the same Orbitune command remained
  GPU-visible as PID `155620`, using 8,264/16,384 MiB at 22% utilization.
  PID `165028` also showed the corresponding command in the process inventory
  but was not listed as a CUDA compute process. Neither was touched. C: had
  18.45 GB free and D: 174.44 GB free. VizWiz review responses remained 0/60;
  Physion++ attempt-03 remained 0/75.
- Rechecked again at 2026-11-30 22:04 JST before the follow-up metadata-only
  work: the RTX 3080 reported 8,259/16,384 MiB and 67% utilization, with
  Orbitune training PID `10056` / CUDA process PID `11000`. Both are outside
  this repository and were left untouched. C: had 20.33 GB free and D: 202.87
  GB. The SoundActions label audit and all tests in this turn ran CPU-only.
- No sealed audit, VizWiz publisher validation/test labels, or private review
  key was opened. No dataset was downloaded in this review.

## Sources

- Current roadmap and prior evidence: `ROADMAP.md` at commit `583853d6`.
- VizWiz: `R2_VIZWIZ_PATH_A_RESULT_20261129.md`,
  `R2_VIZWIZ_CROWD_LABEL_QUALITY_20261129.md`, and
  `R2_VIZWIZ_BLINDED_OBSERVABILITY_REVIEW_20261129.md` from commit `daa86435`.
- Physion++: `R2_PHYSIONPP_BLINDED_REVIEW_PACK_20261128.md` from commit
  `9b8e84d3`.
- X-Capture: `R2_XCAPTURE_PATH_A_RESULT_20261128.md` and
  `R2_XCAPTURE_PATH_A_FOUR_POINT_RESULT_20261129.md` from commit `834f8e67`.
- HiFi-UMI: `R2_HIFI_UMI_2K_DATA_QUALITY_REFRESH_20261129.md` from commit
  `1067bc28`.
- RoboCasa official sources: [dataset overview](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html),
  [LeRobot fields](https://robocasa.ai/docs/build/html/datasets/using_datasets.html),
  [subtask annotation policy](https://robocasa.ai/docs/build/html/use_cases/subtask_annotations.html),
  [official repository licensing](https://github.com/robocasa/robocasa), and
  [leaderboard data restrictions](https://robocasa.ai/leaderboard.html).
- EgoViz multi-output pilot: `R2_EGOVIZ_SHARED_WORLD_STATE_AUXILIARY_PILOT_20261129.md`
  from `codex/r2-egoviz-future-imu-20261129` at `583853d6`.
- Physion++ local train-only rendering-cue receipts, outside Git:
  `physionpp-matched-rendering-cues-20261130-attempt-01/02`; pair-delta data
  are identical across attempts. Human review template:
  `physionpp-blinded-review-20261128-attempt-03/annotation-template.csv`.
- MELD official publisher site: https://affective-meld.github.io/; official
  repository and release description: https://github.com/declare-lab/MELD.
  This was a metadata/terms screen only; no MELD payload was accessed.
