# R2 data-quality status — 2026-12-05

## Decision

The binding constraint is now the **quality and independence of task labels and
source groups**, not lack of model capacity. Existing feature/readout work can
measure narrow tasks, but the inspected sources do not yet support the target
of a small, general four-modality Decision model with high confidence. Do not
start another fit merely because a source has many rows or clips.

This is a current-state synthesis of pinned source audits and existing
development results. It does not alter their historical results, inspect
sealed-audit data, or change any active acquisition.

## Evidence by candidate

| Candidate | Data quality evidence | Current gate |
|---|---|---|
| NLVR v1 synthetic image + text | TRAIN-only pinned audit: 12,410 rows form 1,599 conservative leakage components, with 1,298 train / 301 development components and zero cross-split overlap on IDs, normalized sentences, structured scenes, and image Git object IDs. Follow-up verified all 132 rendered TRAIN permutations for the 11 same-sentence/same-scene opposite-label groups against pinned Git blob IDs. Two groups have identical ordered structured input and directly contradictory labels; the other nine are box-order permutations for order-invariant statements. A metadata-only original-position baseline matches the released final labels on 85.58% (train 85.76%, dev 84.42%); this is not a label-error rate or model result. The paper's 8.2% position disagreement is reported before its post-processing description, so a retention-stage difference may explain the discrepancy, but no post-pruning TRAIN-only statistic verifies that. Two offline blinded reviewer forms for 48 sampled train components are ready; independent judgments are pending. No writer identity field is available. | `NOT_ADMITTED_FOR_FIT_PENDING_LABEL_PROVENANCE_REVIEW`. Narrow synthetic visual reasoning only; do not claim independent-writer or broad multimodal quality. Preserve all examples and labels pending independent provenance review. See [train quality audit](R2_NLVR_V1_TRAIN_DATA_QUALITY_20261205.md), [rendering follow-up](R2_NLVR_CONFLICT_RENDERING_REVIEW_20261205.md), [position-baseline review](R2_NLVR_POSITION_SHORTCUT_REVIEW_20261205.md), and [blinded review package](R2_NLVR_BLINDED_LABEL_REVIEW_PACKAGE_20261205.md). |
| Clotho-AQA audio plus question | TRAIN has 3,422 examples, 856 audio assets, and 564 uploader groups; 41.8% of three-rater labels disagree 2:1. In the 59-uploader publisher-validation cohort, audio plus question was 65.98% versus 65.16% question-only Accuracy; the paired uploader bootstrap interval spans zero. The TRAIN fold audit also found that same-fold best-epoch selection biased its earlier reported OOF probability metrics. | Keep as a narrow, exposed development result. Do not treat as a strong audio-quality or population-level gate. Preserve all disagreement cases. See [label audit](R2_CLOTHO_AQA_TRAIN_LABEL_QUALITY_20261130.md), [fixed-epoch fold audit](R2_CLOTHO_FIXED_EPOCH_TRAIN_FOLD_AUDIT_20261130.md), and [publisher validation](R2_CLOTHO_AQA_PUBLISHER_VAL_RESULTS_20261126.md). |
| BSD35K-CS audio | The full 28,590-record allowlist has only 2,096 uploader proxies after reserving blind-review IDs; 17 of 23 labels have fewer than 200 proxies, five have fewer than 30, and one class has 16 rows. Uploader is only a proxy for independence. Two independent review sheets are still blank; acquisition and media/identity closure remain incomplete. | `NOT_ADMITTED_FOR_FIT`. Completion will not lift the metadata group-support ceiling. Do not drop sparse classes. Preserve the live acquisition; after its terminal state, complete the pre-existing label and identity gates once. See [support ceiling](R2_BSD35KCS_FULL_METADATA_GROUP_SUPPORT_CEILING_20261205.md) and [label-review status](R2_BSD35KCS_LABEL_REVIEW_STATUS_20261205.md). |
| Common Voice English | Spontaneous Speech has 1,569 train clips but only 78 dev and 62 test pseudonymous users. Scripted Speech has 94.96 GB of English audio and no per-split speaker counts in the frozen aggregate metadata. | `CANDIDATE_NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`. Need verified group support, prompt-only controls, exact terms and storage plan before any data access. See [source screen](R2_COMMON_VOICE_AUDIO_SOURCE_SCREEN_20261205.md). |
| SyncReward-Data AV synchronization | 57,099 generated AV clips, but 38,695 have only one rating. Published grouping by `(prompt, generator)` allows prompt variants across splits; 183 benchmark clips came from validation and influenced released checkpoint selection. | `NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT` until each generator's output rights, source provenance, and a fresh prompt-grouped split are cleared. Do not touch the public benchmark. See [source screen](R2_SYNCREWARD_SOURCE_SCREEN_20261205.md). |
| REASSEMBLE AV/sensor manipulation | 4,551 demonstrations, but the publisher's split has 111 train and 37 public-test recording groups, with no verified person/session independence beyond recording ID. | Retain only as a narrow, low-power mechanism candidate; it misses the provisional 200-group screen and its public test is not blind. See [source screen](R2_REASSEMBLE_SOURCE_SCREEN_20261205.md). |
| EgoViz-120 video/sensors | 5,392 clips reduce to 180 capture-session groups. Labels are model-generated and not human-verified; no audio is supplied. | `NOT_ADMITTED_FOR_FIT`; first needs human label validation and larger independent group support. See [source screen](R2_EGOVIZ120_SOURCE_SCREEN_20261205.md). |
| iNaturalist paired Animalia image/audio | 3,610 observer/species-deduplicated CC0 metadata rows (2,694 train / 916 validation), 509 / 129 observer groups. Ancestor aggregation yields eight classes, but only four have ≥10 groups in each split; the four broad classes with usable support are heavily bird-dominated. | `NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`: historical exposure scan covered zero JSONL files; no media hashes, paired label review, or input-necessity evidence. The observed class counts are a task-support screen only. See [taxonomy support audit](R2_INAT_ANIMALIA_TAXONOMY_SUPPORT_20261205.md). |
| E-MM1 five-modality matching | Publisher describes ~1M human good/partial/bad pair ratings and a consensus EShot audio–point-cloud benchmark. Its human-rated subset pairs audio–points, image–points, video–points, and audio–image, but no direct audio–video pair; group-level split independence and inter-rater agreement were not verified. | `NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`: ODC-By covers database rights, not each underlying asset; source-specific media rights remain unresolved. Keep as a metadata-screened lead; no LFS or media acquired. See [source screen](R2_EMM1_SOURCE_SCREEN_20261205.md). |

## Next data work

1. Keep the active BSD35K-CS acquisition untouched, but do not budget further
   class-support recounts; the complete metadata already establishes its
   ceiling. Do not fit on it while the blind label and identity gates are open.
2. Continue source discovery for a rights-clear, task-valid dataset with
   sufficient independent groups and human-reviewed targets. Record source,
   label and group support before considering model choice.
3. Treat image, audio, video, text and any sensor result as separate
   task-specific evidence. For a multimodal claim, require paired-input
   improvements over each single-input and prompt-only control on the same
   source-disjoint examples.
4. Resume Path A fitting only when a candidate passes rights, group/split,
   label, overlap, task-necessity and storage gates. Keep the data and model
   changes separable so a result can be attributed to each.

## Scope

The NLVR source screen read only the pinned official TRAIN annotations and
TRAIN image-tree metadata; no image pixels or official development/test data
were read. No GPU, cloud compute, sealed audit, training run, checkpoint,
active acquisition, or user worktree was changed. The existing audio
acquisition remains in progress and its completion is not an admission
decision.
