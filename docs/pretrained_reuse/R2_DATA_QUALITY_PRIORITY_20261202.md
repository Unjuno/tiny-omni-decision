# R2 data-quality priority — 2026-12-02

## 2026-12-03 evidence update

The frozen LibriSpeech train-clean-100 transcript-choice task has no
dictionary-exact homophone distractors in 13,902 TRAIN rows, but a length-only
word-count-median heuristic reaches 32.07% expected Accuracy on the hard
condition (25% four-choice chance); random-condition length heuristics remain
near chance. Correct option positions are balanced and no within-question
option duplicates were found. This raises a task-validity concern: the prior
validation text-only result cannot be called phonetic skill without a matched
length-only control. The audit only read the pinned TRAIN JSONL and CMUdict; it
did not read validation, sealed data, media, predictions, or model weights.
See [`R2_LIBRISPEECH_TRAIN_HOMOPHONE_AUDIT_20261203.md`](R2_LIBRISPEECH_TRAIN_HOMOPHONE_AUDIT_20261203.md).

The same TRAIN-only candidate pool also supports a potential exact-word-count
negative condition: 13,877/13,902 targets (99.82%) have at least three
cross-speaker, cross-chapter, lexical-overlap candidates with exactly matching
word count and character-length ratio >=0.65. This is only a feasibility
count; phonetic ranking, split-level audit, a frozen variant, and model
evaluation have not been performed. Keep the original Path A task unchanged;
this result justifies a separately versioned candidate construction study.

The no-admission decision below remains in force. A read-only screen of CUHK-X,
MMCSG, and an ambient ADL corpus found no source that clears the current
product-directed multimodal data gate: CUHK-X's reusable license is unresolved,
MMCSG is stated for research under a separate Data License, and the CC BY ADL
source has only 14 participants and no ordinary video task. See
[`R2_MULTIMODAL_DATA_CANDIDATE_RECHECK_20261203.md`](R2_MULTIMODAL_DATA_CANDIDATE_RECHECK_20261203.md).

Common Voice Spontaneous Speech English 5.0 is a more relevant next audio
candidate: the current official card lists CC0, 2,474 validated transcripts,
and speaker-disjoint train/dev/test partitions. Train+dev contain 344 speaker
groups, so this supports only a low-power, task-specific transcript-choice
study. Download still requires the account owner to accept Mozilla Data
Collective terms in its web UI; that step is pending. No dataset payload or
publisher test was accessed. See
[`R2_COMMON_VOICE_SPONTANEOUS_EN_ACCESS_RECHECK_20261203.md`](R2_COMMON_VOICE_SPONTANEOUS_EN_ACCESS_RECHECK_20261203.md).

BSD35k-CS attempt 07 is still live. At 2026-12-03 08:00 JST, 9,275 of 28,590
selected training records had completed, with 17 duration exclusions. A
seed-17 sample of 69 acquired WAVs (three distinct uploader groups per class)
passed independent file-size, SHA-256, and full WAV-decode checks. The
acquisition manifest also shows exact duplicate media identities; the current
frozen prefix diagnostic finds one additional same-class group beyond the
older duplicate-review package. The sample is technical integrity evidence,
not label validation. Both independent audio-label review sheets remain blank,
so BSD35k-CS is not admitted for fitting. Details: [integrity sample](R2_BSD35KCS_ACQUIRED_AUDIO_INTEGRITY_SAMPLE_20261203.md),
[duplicate prefix](R2_BSD35KCS_DUPLICATE_PREFIX_RECHECK_20261203_ATTEMPT03.md),
and [source preflight](R2_BSD35KCS_AUDIO_TRAIN_DATA_PREFLIGHT_20261202.md).

At 08:10 JST, a read-only process check confirmed PID 1644 was still responsive.
The run metadata reported 9,402 completed / 9,420 processed, 18 duration
exclusions, and 28,590 selected records; it still reported no GPU/model use and
no access to non-allowlisted audio or DCASE evaluation media/labels. The live
manifest was locked by the writer, so its declared hash could not be
independently rechecked at this snapshot. This remains acquisition progress,
not a frozen or admitted dataset. The two independent label-review sheets are
still blank; no training is authorized by this evidence.

The AVMIT mixed-CSV annotation audit was retired after the December 1 exposure
corrigendum showed it had aggregated labels for 5,534 IDs from a prior
`sealed_audit` partition. A replacement reads only the pinned 38,231-row
TRAIN-only JSONL (`a22632b9...fab8`), closes the old CLI before any input open,
and keeps the source not admitted. It identifies 21,625 parsed YouTube source
groups, but 14,816 rows lack a parsed source ID; votes are absent from this
metadata, so label agreement is unknown. No validation/test/sealed artifact,
media, feature or model was opened. See [the TRAIN-only audit](R2_AVMIT_TRAIN_METADATA_ONLY_AUDIT_20261203.md).

## Decision

`NO_NEW_DATASET_ADMITTED_FOR_A_BROAD_MULTIMODAL_QUALITY_CLAIM`.

The limiting evidence is the number and quality of independent labeled sources,
not a shortage of fusion branches. The existing results support narrow,
task-specific development conclusions. They do not support the project-wide
95–98% target or a general four-modality claim. Do not start another model fit
until a dataset passes the source, group, label, and task-necessity gates below.

The original 2026-12-02 synthesis below was read-only: it opened no new media,
annotation, model, feature cache, public test, or sealed-audit payload; it ran
no model or GPU job and changed no existing dataset, run, checkpoint, or user
worktree. The separately labeled 2026-12-03 update above records a 69-file
audio integrity sample and identifies its scope explicitly.

## Evidence that changes the next action

| Source/task | Rows or clips | Independent support currently established | Label/task evidence | Disposition |
|---|---:|---|---|---|
| MAVD traffic AV Decision | 540 clips | 19 parent recordings across four sites; truck-positive labels occur in nine parent recordings | Joint fusion exceeds audio-only by +3.56 pp Accuracy in a paired parent-recording bootstrap (95% interval +1.88 to +5.19 pp); this is exposed development CV and rare-class support is weak | Preserve as a narrow positive fusion result. No more tuning on its exposed validation; obtain new independently recorded positives before broad claims. |
| Greatest Hits material/action/reaction | 32,582 questions over 409 development parents; fixed partition has 308 train parents and 101 validation parents | 21 train and five validation date groups; actor/site identity across dates and near-duplicate independence are unknown | Three native targets and synchronized inputs exist, but only 21 visually reviewed examples; source labels and physical AV contact timing are not independently certified. Scoped exploratory use only. | Keep current split and artifacts. Do not call it a certified both-required or unseen-actor/site benchmark. |
| Perception Test train annotations | 7,392 MCQA questions over 2,184 train videos; 1,883 videos co-locate MCQA, action and sound labels | Participant/session/script IDs are absent from the training metadata; identical wording collapses to 132 templates | Co-location is promising for auxiliary losses, but does not prove MCQA requires both AV inputs. Earlier cohorts are exposed. | No new fit/selection on these cohorts. Seek stronger group identity and an unexposed task. |
| RoboCasa multi-output temporal study | 9,846 train queries / 548 scene groups in four simulated workflows | Scene groups exist, but target support differs by task and objective; the fixed cross-task Y-action label is constant neutral on all 1,698 NavigateKitchen rows | The pooled action label rewards a metadata-only prior on NavigateKitchen. A 4-second learned future-DINO predictor still loses to persistence; stage targets are simulator-derived and exist in only two tasks. There is no audio. | Do not add branches/losses to this pooled target. Keep action tasks and future-state/video objectives separate, use scene-grouped folds and persistence/task-prior baselines, and require each auxiliary target to beat its own baseline before sharing it. |
| RoboCasa Pick-and-Place gripper command | 3,958 same-time command queries; 1,841 train / 2,117 exposed validation, 198 validation scene groups | The target is demonstrated `open/close` command at the same timestamp, not a future action or human-preferred action. Third-party assets' rights remain unresolved. | Current gripper position alone reaches 89.51% Accuracy; removing those two dimensions drops state-only to 68.02%. Task+state+text+video has 100% train Accuracy but 74.96% validation Accuracy, NLL 1.344, ECE .204. One task has a single instruction across all episodes. There is no audio. | Treat as a shortcut/alignment warning, not a multi-branch quality result. Do not reuse its exposed validation. A future-action target, new independent scenes, task diversity, and rights review are required before another fit. |
| AVMIT train annotations | 54,559 eligible rows; 10,111 development proxy groups | Groups inferred from YouTube IDs or filename stems, not certified source identities | Three human ratings per clip; the annotation audit included the prior sealed split, the advertised feature archive returned 403, and rights to underlying videos remain separate | Do not reuse the exposed partition as blind evaluation. No feature fit until retrieval, rights, split, and exposure gates are resolved. |
| ADL audio/vibration | 8,615 trials in the complete source | 14 human participants, one room; five sensor devices repeat each underlying trial | One activity label per event; no video or independent multi-output targets | Not enough independent participants for product-quality selection. Do not reacquire: the complete verified acquisition already exists. |
| AV-Skills | 2,862,653 conversation rows | Independent recording/source count and held-out grouping are not established | Generated/transformed open-ended AV conversations; non-commercial-only dataset and derivative-work terms; underlying media keep source-specific rights | Not compatible with product-directed training. Metadata-only screen; do not use to inflate rows. |
| AVCC conversation turn-taking | 408 segments from 29 whole videos; 17 train / 5 validation / 7 test videos (publisher-reported) | Video-disjoint split is described, but only five validation video groups | The task is meaningful audiovisual next-speaker / hold-shift prediction with a publisher-reported human reference study. Dataset access is gated, CC BY-NC 4.0 / non-commercial only, and source media are YouTube/Twitch. | `NOT_ADMITTED_FOR_PRODUCT_DIRECTED_PATH`; no access request or personal information submitted. Five validation groups also fail the provisional 200-group screen. Metadata-only record: [AVCC preflight](R2_AVCC_SOURCE_PREFLIGHT_20261202.md). |
| AVQA audio-visual question answering | Official page identifies YouTube video IDs and timestamps; exact independent split counts were not verified | Video-level grouping is possible from listed IDs, but validation group/class support and content overlap remain unknown | Manually annotated four-choice questions carry `View`, `Sound`, or `Both` relation tags. This is a useful matched-ablation design reference, not proof that `Both` questions truly require both modalities. | `NOT_ADMITTED_FOR_PRODUCT_DIRECTED_PATH`: official terms limit use to personal/classroom purposes and prohibit commercial advantage; original VGG-Sound/YouTube rights remain separate. Metadata only; [AVQA preflight](R2_AVQA_SOURCE_PREFLIGHT_20261202.md). |
| CATER synthetic temporal object decision | Preserved local cohort: 1,196 train / 308 validation video groups; all 1,504 media file hashes and group separation reverified | Zero video-ID or exact media-hash overlap; validation was already used for checkpoint selection and is exposed | Existing saved Path A report has 1,120 validation queries. Video Accuracy/NLL/Brier/ECE = 0.1884/1.8816/0.8370/0.0170; text-only = 0.1946/1.8811/0.8369/0.0139. Variable 5–10 option counts give 14.68% expected uniform-random accuracy, not 25%. Video-minus-text macro Accuracy interval includes zero; temporal/shuffled/permuted-video aggregate metrics are nearly unchanged. The report reuses a checkpoint, lacks training history, and its original training directory is absent. | Preserve as a weak synthetic temporal diagnostic, not a natural video quality result. Keep `REVIEW_NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`: exact pre-generated archive/embedded-asset rights are unresolved despite the upstream README's Apache-2.0 statement and CLEVR lineage. Do not rerun or tune on the exposed validation. [Artifact reconciliation](R2_CATER_PRESERVED_ARTIFACT_RECONCILIATION_20261202.md). |

Evidence sources: [MAVD parent support](R2_MAVD_PARENT_TARGET_COVERAGE_20261201.md), [MAVD paired uncertainty](R2_MAVD_PARENT_RECORDING_BOOTSTRAP_20261202.md), [Greatest Hits review](R2_GREATEST_HITS_SOURCE_REVIEW_RESULTS_20261017.md), [Perception Test coverage](R2_PERCEPTION_TRAIN_MULTITASK_COVERAGE_20261202.md), [AVMIT exposure correction](R2_AVMIT_SEALED_LABEL_EXPOSURE_CORRIGENDUM_20261201.md), [ADL full reconciliation](R2_ADL_FULL_SOURCE_RECONCILIATION_20261201.md), and [AV-Skills source gate](R2_AV_SKILLS_SOURCE_GATE_20261202.md).

For the RoboCasa multi-output row, see the [task-semantics audit](R2_ROBOCASA_ACTION_OPTION_TASK_SEMANTICS_20261201.md), [train-only temporal target-support audit](R2_ROBOCASA_TEMPORAL_HORIZON_SUPPORT_20261201.md), [4-second scene-grouped prediction comparison](R2_ROBOCASA_FOUR_SECOND_GROUP_CV_20261201.md), and [shared-gradient diagnostic](R2_ROBOCASA_MULTITASK_GRADIENT_DIAGNOSTIC_20261201.md). For the Pick-and-Place row, see the [gripper decision diagnostic](R2_ROBOCASA_PICKPLACE_GRIPPER_DECISION_20261201.md). Distinct losses are an experimental way to encourage functional specialization; they do not establish target quality or improved downstream decisions.

## Required admission gates for the next source

1. Pin the publisher revision, data terms, and exact archive/file hashes before
   acquisition. The grant must cover the intended model-training use; repository
   code licenses do not grant rights to embedded media.
2. Establish the true independent unit (person, recording session, source
   video, scene, or site) from publisher metadata. Row, clip, device, question,
   and filename counts are not substitutes for that unit.
3. Show train and validation support per target/class after grouping, report
   rare-positive group counts, and check exact plus normalized/perceptual
   overlap against prior project use. Keep all difficult examples and classes.
4. Audit how the labels were produced, their ambiguity, and their relationship
   to the input. For an AV claim, define the target before evaluation and use
   matched query-only, audio-only, video-only, and fused controls. Input
   co-location alone is not proof of complementary information.
5. Keep public-test and sealed-audit labels out of source selection, split
   design, model selection, and repeated inspection. Do not convert a previously
   exposed split into a new blind set by renaming it.
6. Only after these gates pass, create a small frozen-feature Path A run with
   source-grouped validation. Save sample IDs, group IDs, split and content
   hashes, label counts, and per-class metrics before model fitting.

The provisional 200-independent-group floor remains a screening threshold,
not proof that a task is easy or that labels are reliable. The minimum support
must also be judged per class and per target. If no source clears these gates,
continue R1/runtime and data-source work; do not compensate with more capacity,
more epochs, repeated data, or synthetic labels.

## Next action

Prioritize a **new, rights-cleared source with auditable independent groups and
human-verified task labels**, after checking the source inventory for prior
downloads and exposure. Prefer sources that provide task-relevant recordings
from multiple independent people/sites and meaningful target support. Preserve
the existing MAVD and Greatest Hits results as bounded development references;
do not refit their exposed splits. A new source is admitted only after the
gates above are demonstrated from pinned source metadata and split-level counts.

No new source passed that gate in this update. The overall Omni objective and
the four-modality quality target remain open.

## 2026-12-03 follow-up — EgoCom multi-output candidate

EgoCom is a strong task-fit lead for a narrow AV turn-taking / next-speaker Decision with optional speech-onset or transcript auxiliary objectives, but is `REVIEW_NOT_ADMITTED_FOR_FITTING`: 39 conversations / 34 speakers are below the provisional independent-group gate, the published split has not been verified as conversation/speaker disjoint, and the data-specific license and participant-consent scope remain ambiguous. No archive, media, transcript, split metadata, or weights were accessed. A small output-branch study is not justified until those data gates clear. Full pinning, proposed controls, and the evidence-based multi-output interpretation are in [the source screen](R2_EGOCOM_MULTIOUTPUT_SOURCE_SCREEN_20261203.md).
