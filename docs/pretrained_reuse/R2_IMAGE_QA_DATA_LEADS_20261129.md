# Image-QA data leads — 2026-11-29

This is a read-only source screen prompted by the TallyQA finding that the
current task has sparse repeated-question image contrasts. No payloads,
annotations, images, models, or evaluation rows were downloaded or opened.

| Candidate | Data design | Rights and provenance gate | Disposition |
|---|---|---|---|
| VQA v2 | Official release lists 200,394 train and 95,144 validation complementary pairs. Each pair has the same question, different images, and different answers; each question has ten human responses. | VQA annotations are CC BY 4.0. Its real images are COCO photos whose rights are not granted by the annotation license; COCO delegates image use to Flickr terms and the user. | Strong contrast-task lead; keep unadmitted until an image-rights-cleared subset, vote rule, and image/question-group splits are established. See [the pair follow-up](R2_VQA_V2_COMPLEMENTARY_PAIR_FOLLOWUP_20261129.md). |
| GQA | The official project describes 22M compositional questions on scene graphs, including binary, open, and alternative-choice questions, with semantic programs and bias balancing. | Official GQA download docs do not state the annotations' license. Authors say images come from COCO and Flickr and graphs are based on Visual Genome. The upstream Visual Genome CC BY statement does not automatically establish rights for GQA-created question annotations or the COCO/Flickr photos. | High-volume task-design lead only; do not fetch or train pending exact annotation and image rights, independent split proof, and a fixed option contract. |
| Visual7W | Official project provides telling QA with textual choices and pointing QA with grounded image regions. Published metadata describes 327,939 QA pairs over 47,300 COCO images. | Official project landing page has no dataset license statement. A legacy local candidate manifest says `MIT (labels); images: source terms`, which does not clear the underlying COCO photos or provide verified annotation provenance. | Attractive native four-choice design, but keep unadmitted pending direct source license and image-rights verification. |

## Evidence and implications

- The [VQA official download page](https://visualqa.org/download.html) lists the
  complementary-pair files and documents their same-question/different-image/
  different-answer relationship; the [VQA terms](https://visualqa.org/terms.html)
  license its annotations CC BY 4.0. COCO's [official terms](https://cocodataset.org/dataset/termsofuse.htm)
  say it does not own image copyrights and defer image use to Flickr terms.
- The [GQA project page](https://cs.stanford.edu/people/dorarad/gqa/) describes
  22M compositional questions, reduced question-type answer bias, and structured
  semantics. The [official download schema](https://cs.stanford.edu/people/dorarad/gqa/download.html)
  exposes image IDs, questions, answers, balance flags and semantic programs,
  but has no explicit license text. The page says its photographs come from
  COCO and Flickr and its scene graphs are based on Visual Genome.
- The [Visual7W project page](https://ai.stanford.edu/~yukez/visual7w/) links
  image, telling-QA and pointing-QA files and describes a large multiple-choice
  QA collection. The [data collection page](https://ai.stanford.edu/~yukez/visual7w/data_collection.html)
  says its annotations were collected from AMT; neither page supplies a clear
  dataset license. A local candidate manifest lists MIT only for labels and
  refers image rights to the source; it is not a grant for COCO images.

## Next data-first action

Seek a source-author confirmation or a pinned image subset whose own rights
permit product-directed model development. If that gate clears, audit source
asset IDs and hashes against prior corpora, identify candidate images where
the same question has different consensus answers, quantify answer-vote
ambiguity and option-position balance, then freeze train/validation/sealed
audit splits by both image and question groups. Do not begin a BERT-family
sweep or image-model fit before that audit. A BERT-family candidate can be
compared later as the text tower on the admitted matched task; it cannot
replace the image input or repair missing/ambiguous labels.
