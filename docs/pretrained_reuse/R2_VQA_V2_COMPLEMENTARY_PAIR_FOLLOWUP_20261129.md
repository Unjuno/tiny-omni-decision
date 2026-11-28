# VQA v2 complementary-pair follow-up — 2026-11-29

## Finding

VQA v2 has a stronger potential contrast design than the 16-choice TallyQA
probe. Its official download page lists 200,394 training and 95,144 validation
complementary pairs. The page defines each pair as the **same question** on
**two different images** with **two different answers**. This directly
controls the question wording and makes the image necessary to select between
the pair's answer candidates. It is therefore a plausible data source for an
image-conditioned Decision task and a better match to the user's data-quality
priority than another BERT architecture sweep.

The official page also reports ten human answers per VQA question. A future
task adapter should preserve those votes and predefine a consensus/ambiguity
rule; the pair list's distinct `multiple_choice_answer` values alone do not
prove that every annotator agrees or that every example has an unambiguous
two-choice target. No annotation rows or pair-list payload were downloaded or
opened in this follow-up.

## Admission remains blocked on image rights

VQA Consortium annotations are CC BY 4.0, but VQA v2 real images come from
COCO. COCO says it does not own those image copyrights and that users must
follow Flickr's terms; it assigns responsibility for image use to the user.
The VQA page's annotation grant therefore does not establish product-directed
training rights for the linked images. Neither the project allowlist nor the
source screen has established a pinned, sufficiently large per-image subset
with terms approved for this use. Keep `REVIEW_NOT_ADMITTED`; do not fetch image
or annotation payloads, build train/validation/audit splits, or fit a model
until this gate is resolved.

## If the rights gate is resolved

1. Pin the VQA source revision, files and hashes. Verify image-level rights and
   retain the required attribution/provenance for every admitted asset.
2. Reconcile complementary-pair IDs to question/annotation IDs and image
   identities. Check both members remain in one source split, exact question
   normalization, distinct image hashes, answer votes and contradictory
   annotations. Audit whether the chosen frozen visual encoder was pretrained
   on COCO or these images; if overlap cannot be ruled out, report it as a
   transfer limitation and avoid a clean-generalization claim.
3. Make the two pair answers the supplied options with order determined only
   by a fixed seed and pair ID. Keep the target derived from the current
   image's annotator votes, not from option position. Do not duplicate pairs
   to balance labels.
4. Group splits by image and normalized question (or connected components if
   pair/question/image edges require it); hash train, validation and a separate
   sealed audit. Do not treat the already published VQA validation/test as
   blind project evidence.
5. Compare joint image+question against matched question-only, image-zero and
   image-swap controls. Measure per-answer-consensus strata and option-order
   balance before any capacity or BERT-family comparison.

## Sources

- [Official VQA download page](https://visualqa.org/download.html): pair counts,
  train/validation lists, question/annotation schema and download terms.
- [VQA Terms of Use](https://visualqa.org/terms.html): annotation CC BY 4.0.
- [COCO Terms of Use](https://cocodataset.org/dataset/termsofuse.htm): image
  copyright and Flickr-terms responsibility.
- [Existing VQA v2 source screen](R2_VQA_V2_SOURCE_SCREEN_20261126.md): prior
  read-only review; this follow-up adds the complementary-pair task design.

This follow-up used official web pages only. It did not access dataset
payloads, images, annotations, model artifacts, GPU, or sealed evaluation data.
