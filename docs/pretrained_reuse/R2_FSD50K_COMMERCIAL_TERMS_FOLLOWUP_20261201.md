# FSD50K commercial-use terms follow-up (2026-12-01)

## Current disposition

Keep FSD50K `REVIEW_NOT_ADMITTED_FOR_NEW_PRODUCT_DIRECTED_FIT` until its
curators clarify commercial use for the intended model and artifact. The
official Zenodo record says that each source clip retains its own Freesound
license, while the dataset compilation is separately labeled CC BY; it also
states that the interaction between these licenses warrants further
investigation and explicitly asks commercial users to contact the curators.
Filtering to CC0 and CC BY clips therefore does not, by itself, resolve the
curation, metadata, annotation, or model-training rights question.

This narrows the earlier `R2_FSD50K_ADMISSION_20261013.md` conclusion that
31,566 development train clips were eligible. That number remains a correct
count of clip-level CC0/CC-BY train records under the recorded filter, but is
not a legal admission for commercial/product-directed fitting. Do not start a
larger FSD50K fit or add new FSD media until written terms are clarified. Do
not delete or rewrite historic data, runs, or metrics; they remain preserved as
prior research artifacts and are not promoted as product evidence.

## Dataset-quality value remains, with limits

The official record reports 51,197 human-labeled clips and 200 classes. Its
dev set contains 40,966 clips and a train/validation split; dev and evaluation
are uploader-disjoint. The dev labels may be incomplete, so an absent label is
not a verified negative. These properties make it a potentially valuable
audio-coverage source if rights clear, but do not make it a general multimodal
Decision benchmark. The exposed evaluation set was not opened or used here.

## Scope and next action

Read-only review of the official Zenodo record and its metadata description;
no media, labels, evaluation members, or new artifacts were downloaded. No
curator was contacted, no personal information was submitted, and no model,
GPU, or paid compute was used. The next gate is project authorization to
request written commercial-use clarification, followed by a clip-level
attribution manifest and task-label observability audit if terms permit.

## Primary source

- [Official FSD50K Zenodo record, DOI 10.5281/zenodo.4060432](https://zenodo.org/records/4060432)
- [FSD50K paper](https://signalprocessingsociety.org/sites/default/files/uploads/publications_resources/docs/FSD50KFonseca.pdf)
