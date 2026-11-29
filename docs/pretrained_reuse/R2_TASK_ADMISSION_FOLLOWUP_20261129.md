# R2 task admission follow-up — 2026-11-29

## Decision

No currently screened source is ready for another product-directed joint
Path A fit. Existing data and completed experiments were reviewed before
considering new acquisition. This is an admission update, not an assertion
that no suitable public dataset exists.

The next experiment must not be selected by modality availability alone. It
needs (1) documented rights for the intended use, (2) a source-grouped split
with enough independent groups, (3) labels observable from the supplied inputs,
(4) a task whose correct option is unambiguous, and (5) untouched evaluation
data. For a multimodal claim, aligned joint input must be compared with matched
single-input, missing-input and shuffled-input controls.

## Candidate status

| Source | Data/rights evidence | Existing quality or integrity evidence | Current disposition |
|---|---|---|---|
| [UrbanEgo](R2_URBANEGO_SOURCE_SCREEN_20261129.md) | Official Zenodo v1 declares CC BY 4.0; metadata lists 8 RGB/depth/IR/IMU/GPS runs (7.58 GB). No media downloaded. | One wearer, repeated/overlapping routes, no official split, and automatic YOLO11x/BoT-SORT detections rather than human-verified Decision labels. At most 8 sessions and only one participant group. | `REVIEW_NOT_ADMITTED` for quality/fusion fitting. Keep only as an engineering-data lead; do not acquire 7.58 GB until a defensible target and independent groups exist. |
| [X-Capture](R2_XCAPTURE_SOURCE_SCREEN_20261128.md) | Pinned dataset card declares MIT; object-level 400/100/100 train/validation/evaluation split; 4 capture points per available object. | Four-point joint retrieval reached 2.40% top-1 over 100 options (1% chance), with object-cluster accuracy difference from two-point training uncertain. Matched validation NLL/Brier improved slightly, but validation selected the checkpoint and severe overfit began after step 20. | `ALLOW_NARROW_DEVELOPMENT_ONLY`; do not promote or retune. Evaluation IDs/media remain unopened, but the selected validation candidate is too weak to justify spending the held-out partition now. |
| [CLEVRER](CLEVRER_UNIQUE_COVERAGE_V2_RESULTS.md) | Pinned synthetic source revision `98b842082ba4f7c18b6b9e3f39145871782a65ef`, CC0-1.0; splits grouped by video scene. | Increasing train coverage from 256 to 768 unique scenes improved selected macro Accuracy 38.87%→45.90% and NLL 1.1830→1.1322 on the same exposed 256-scene/512-question validation. Gain was concentrated in static descriptive items; temporal-descriptive Accuracy changed 35.94%→38.28% with intervals including zero. A separate generated-tone temporal task reached 83.51% joint vs 75.14% audio-only, but used a small exposed/overfit validation and synthetic audio energy. | More unique scenes helped a controlled synthetic task, but this does not establish natural video/AV quality. The candidate scenes were already used; do not retune these validations or claim a fresh pool. |
| [TallyQA / Visual Genome AMT subset](R2_TALLYQA_VG_AMT_SOURCE_SCREEN_20261110.md) | Pinned TallyQA annotation/code license is Apache-2.0; selected Visual Genome media use the publisher's CC BY 4.0 grant. The adaptation used 3,494 unique image groups and a deterministic split with zero image and normalized-question overlap. | On the 801-question exposed validation, image+question Accuracy was 55.93%; question-only was 56.30%. Image-zero and image-shuffled controls for the joint checkpoint fell to 50.56% and 50.19%, so the model used image features without beating the separate question-only model in Accuracy. The learning curve overfit. Official test/sealed audit were not opened. | `DEVELOPMENT_PROBE_COMPLETE_NOT_PRODUCT_ADMITTED`; no tuning on this validation. It is a text-conditioned counting task, not text-free general image quality or a joint-input pass. |
| [VizWiz answerability](R2_VIZWIZ_TRAIN_ANNOTATION_PREFLIGHT_20261129.md) | Official page declares CC BY 4.0; publisher train has 20,523 image/question rows with ten crowd answers each. Only publisher train annotations and images were opened. | Exact-media split is frozen: 15,392 train / 5,131 exposed validation, zero question/image/media overlap. Path A paired image+question is 79.85% row accuracy / 0.4347 NLL; image-zero and shuffle controls degrade. Train-only label audit finds 49 conflicts and 437 ties among 4,149 unanswerable rows, versus 0 conflicts and 311 ties among 11,243 answerable rows. A train-only audit of all 15,081 unique assets finds smaller encoded size and lower coarse edge/sharpness proxies for label 0; the pattern also appears in agreeing-crowd rows and is much weaker among ties. These are descriptive, confounded associations and do not establish visual unanswerability. A 60-item label-blinded observability packet has no recorded human responses yet. Publisher validation/test labels remain unopened. | `DEVELOPMENT_PROBE_COMPLETE; VISUAL_OBSERVABILITY_REVIEW_PENDING`; no rows relabeled/removed, do not add capacity or use publisher validation/test labels. Freeze human responses before opening the private key; retain exposed-validation status. See [image-proxy audit](R2_VIZWIZ_TRAIN_IMAGE_QUALITY_AUDIT_20261129.md). |
| [VQA v2 complementary pairs](R2_VQA_V2_COMPLEMENTARY_PAIR_FOLLOWUP_20261129.md) | Official annotations are CC BY 4.0. Real-image pixels come from COCO, whose terms defer to Flickr and leave image-use responsibility with the user; a product-ready per-image-rights subset is not established. | Official page lists 200,394 train and 95,144 validation pairs where the exact question is shared across two images with different answers. Ten annotator answers are available per question, so vote ambiguity can be measured. Payloads and images remain unopened. | Promising image-required task/data design; `REVIEW_NOT_ADMITTED` pending a pinned image-rights grant and split audit. Do not acquire or train yet. |
| [GQA](R2_IMAGE_QA_DATA_LEADS_20261129.md) | Official download documentation does not state an annotation license. Its authors say images come from COCO and Flickr; the scene graphs derive from Visual Genome. | The paper reports 22,669,678 generated questions over 113,018 images, balanced by question type and carrying semantic programs. It is a substantial data lead, but not a frozen supplied-option dataset. No payload accessed. | `REVIEW_NOT_ADMITTED`; do not infer GQA annotation rights from the upstream Visual Genome CC BY notice, or infer COCO/Flickr image rights. Reconsider after rights and split provenance are verified. |
| [Visual7W](R2_IMAGE_QA_DATA_LEADS_20261129.md) | Official landing page links telling/pointing data and images but does not state a dataset license. A local candidate manifest lists MIT for labels and source terms for images; this is not enough to clear underlying image rights. | The task offers four text choices or grounded visual answers; published sources report 327,939 QA pairs over 47,300 COCO images. This is a better native Decision format than open-ended VQA, but is image-only. No payload accessed. | `REVIEW_NOT_ADMITTED` pending direct confirmation of label and image terms; do not reuse the manifest's license shorthand as an image grant. |
| Physion++ | The existing project corpus and train-only VideoPrism feature cache are available; its 652 train media were hashed and cached. | Train-only cue screen found no detectable difference in ten coarse low-level features across 75 matched pairs, but did not establish label observability. Both local blinded-review forms have 75/75 blank entries; answer keys remain unopened. | Keep quality fitting gated on a completed blinded observability review. Do not treat cached features or row count as label-quality evidence. |
| [SoundActions v2](R0_R2_TEXT_BERT_DATA_FOLLOWUP_20261129.md#additional-data-first-candidate-check-soundactions-v2) | Version 2 metadata/labels are CC BY 4.0; no media were downloaded. | 365 recordings from one recordist; 31/365 PerceptionType labels are unknown and only 158 unanimous. Same labels were used in a published five-fold study. Paper results indicate audio-only (0.66) exceeds audio+video (0.60); VideoPrism pretraining overlap is unknown. | Screened lead only. Too small and source-limited for cross-person or both-input quality claims; do not start a product-directed fit. |
| [AVQA](R2_AVQA_SOURCE_SCREEN_20261128.md) | The official annotation terms reviewed permit personal/classroom use, not the intended product-directed use without prior written permission; underlying VGG-Sound/YouTube media rights are unresolved. | Official metadata describes 57,335 audio/video questions and a Both tag, but source-video grouping and split overlap are unverified. No payload was accessed. | `REVIEW_NOT_ADMITTED`; do not fetch annotations or reconstruct videos until rights are documented. |
| [KilometerAudio](R2_KILOMETER_AUDIO_SOURCE_SCREEN_20261128.md) | The official page does not establish package annotation rights, reuse rights for underlying videos, or access conditions for the intended use. | Its task design explicitly requires audio and video, but there is no training split; the linked question package was not inspected, validation overlaps earlier challenge questions, and the 218 test-video groups are a reserve audit cohort only. | `RESERVE_ONLY`; do not open package/test or select a candidate with it. Reconsider after rights and package contents are verified and a candidate is frozen. |

The VizWiz initial split sensitivity analysis is historical. The frozen
75/25 split now includes exact image hashes, has zero cross-split question and
media overlap, and was used for the completed Path A development evaluation.
The 60-item train-only visual-observability packet is stratified, not a
representative prevalence sample; its response template is blank, and its
private label key must remain unopened until the response CSV is frozen. The
[packet record](R2_VIZWIZ_BLINDED_OBSERVABILITY_REVIEW_20261129.md) holds its
protocol and integrity receipts. The internal validation has already been
exposed to model selection and is not a blind audit.

## What this changes

An additional train-only contrast audit of the corrected 16-choice TallyQA
task parsed only its top-level `train` array and stopped before the combined
manifest's `validation` array. Among 2,478 rows, it found 2,073 normalized
question strings and 2,236 image hashes, with no contradictory answer for the
same normalized-question/image pair. Only 65 repeated question strings had
different answers across images (270 image incidences); at most 87 disjoint
pairs are possible within those question groups, and a deterministic greedy
packing found 82 pairs without reusing any image globally. All rows retained
the same 16 answer choices. This is too little repeated-question contrast
coverage to justify another broad image-decision fit; it is a data coverage
limitation, not evidence that image information is useless. The audit summary
is in `D:\CodexArtifacts\pretrained-reuse-r2\tallyqa-train-contrast-audit-20261129\train-contrast-summary.json`;
the source manifest hash is
`1456148a9ed38738b1db86826b4361b8268986ea267809e2239f12d5c6249f21`.
The summary SHA-256 is
`7f9758b4693d40f8328766404c5f234ecfd42782880458ed471720f3e1f01a8f`.
The parser and CPU regression tests are `scripts/audit_tallyqa_train_contrast.py`
and `tests/test_audit_tallyqa_train_contrast.py`.

- Do not equate more examples, more modalities, or a usable encoder with a
  valid Decision dataset. CLEVRER's larger unique-scene pool improved static
  descriptive results but not temporal performance; X-Capture's additional
  unique points improved probability scores modestly but left retrieval near
  chance; TallyQA's image ablations showed image use but no accuracy gain over
  its language control.
- Do not run another BERT sweep on exposed text validation/test cohorts. The
  matched four-modality LINE DistilBERT result also shows that a task-specific
  text gain can trade away Image performance; see the linked BERT follow-up.
- Keep the R2 multi-input gate open. Existing weak/negative probes do not prove
  a model-family ceiling, but they do not justify another unfrozen fit on the
  same data either.

## Next admissible work

1. Continue read-only source and rights review for a fresh, naturally recorded
   task with usable group IDs and labels whose observability can be checked.
2. For Physion++, obtain completed independent blinded judgments on the
   existing train-only cards before considering another fit. The answer key
   stays sealed during that review.
3. For each newly admitted source, freeze record IDs and preprocessing first;
   audit duplicate/contradictory labels, option-position baselines, source
   overlap, missing modalities, and group counts before feature extraction.
4. Start with a small CPU/runtime smoke and data-only accounting. Fit only
   after the source and task gates pass; preserve the evaluation partition for
   one frozen candidate evaluation.

No model, source corpus, feature cache, checkpoint, sealed audit, or running
process was modified while preparing this follow-up. The review read only
existing reports, manifests, and the two blank train-only response templates;
it did not open their separate answer keys.
