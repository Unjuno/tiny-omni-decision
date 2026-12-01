# Wikimedia Commons train audiovisual source screen — 2026-11-30

## Disposition

`REVIEW_NOT_ADMITTED`. Do not download media or fit a model from this lead yet.
This is a metadata-only source screen; it is not a rights clearance, dataset,
or task-quality result.

## Inventory and task fit

- Wikimedia Commons' `Videos of trains` category lists 174 direct video files
  and several subcategories. The page does not establish that these are 174
  independent recordings, that their audio tracks are present/useful, or that
  they have source-group metadata suitable for a split.
- `Trains on level crossings` lists 566 media files across multiple pages, but
  the category includes still images and subcategories. It is not a count of
  usable audiovisual recordings and cannot be added to the train-video count
  without deduplication.
- Neither category provides a common task label or supplied-option decision
  protocol. A possible future task (e.g. deciding whether an audible warning
  occurs while a train occupies a crossing) would require checking every
  selected file's streams, time alignment, event observability, and human-label
  agreement. The labels cannot be inferred from category membership.
- The provisional acceptance policy requires at least 1,000 examples and 200
  independent source groups for a task to be eligible for PASS. Current public
  category counts do not demonstrate either threshold; repeated clips,
  uploader/session grouping, and category overlap could reduce the true counts.
- Commons requires license checks on individual file description pages. A
  category-level page is not one blanket media license. Attribution/share-alike
  and source-media rights must be captured per file before admission.

## Data-quality decision

This is a lead for a possible narrow real-world AV event task, not evidence for
a general multimodal decision model. The key missing item is not model
capacity: it is a sufficiently large, independently grouped set with verified
audio/video streams and defensible time-grounded labels. Stop this source path
before media retrieval unless a broader query can first show the required
group count and per-file rights metadata. Do not use these categories as
training labels, validation, or evaluation examples.

No media payload, file-description license, or annotation was opened or
downloaded. No GPU, model, or sealed/test data was used.

## Sources inspected

- [Videos of trains category](https://commons.wikimedia.org/wiki/Category:Videos_of_trains),
  metadata viewed 2026-11-30.
- [Trains on level crossings category](https://commons.wikimedia.org/wiki/Category:Trains_on_level_crossings),
  metadata viewed 2026-11-30.
- [Commons reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia/en)
  and [first steps on reuse](https://commons.wikimedia.org/wiki/Commons:First_steps/Reuse):
  individual file pages state license conditions.
- Repository policy: `docs/pretrained_reuse/R0_QUANTITATIVE_ACCEPTANCE_POLICY_20261031.md`.
