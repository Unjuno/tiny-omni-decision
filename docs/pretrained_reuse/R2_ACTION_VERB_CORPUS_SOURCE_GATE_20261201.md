# Action Verb Corpus source gate — 2026-12-01

## Decision

The Action Verb Corpus (AVC) is a **highly relevant but not admitted** lead for
a small, task-specific shared-latent pilot. It contains synchronized audio,
video, hand/arm motion, and spoken action descriptions. The publisher describes
46 recordings by 12 people containing 390 instances of “take,” “put,” and
“push.” The annotations include manual transcripts, moved-object identities,
destinations, and hand/object contact. Those targets could support separate
language, audio, vision, and motion objectives around a shared temporal state.

The data is too small to establish broad generalization: independent support
is at most 12 people and 46 recordings before any group-held-out split, with
only three simple action verbs. More critically, the OFAI project page labels
the source CC BY 4.0, while the Zenodo record's version description says CC
BY-NC-SA 4.0. Although the Zenodo API's structured license field says CC BY
4.0, this does not resolve the conflict with the record's own license text.
Do not access or train on the files until OFAI clarifies the governing terms in
writing for model development and commercial use.

## Pinned metadata and inventory

- Publisher page: <https://www.ofai.at/resources/avc>, accessed 2026-12-01.
- Dataset DOI: `10.5281/zenodo.5140014`; record modified 2024-07-19.
- Zenodo API record: <https://zenodo.org/api/records/5140014>.
- Published archive metadata totals approximately 590.7 MB across ten files;
  the record's separate “data volume” field says 37.4 GB. This discrepancy is
  unresolved; no payload or range was requested.
- Relevant advertised files include synchronized video, schematic animation,
  tracked hand/object positions, CSV/ELAN annotations, and reference paper.
- The publisher says data was recorded in 46 episodes with 12 humans and
  includes German utterances describing actions. No independent train,
  validation, or test split is documented in the metadata screen.

## Access boundary and next gate

This was metadata-only. No archive, annotation file, video, transcript, or
person-level record was downloaded or opened. No model, fitting, evaluation,
or GPU was used. No communication was sent to the publisher.

Before any payload access, obtain a written license clarification and confirm
commercial model-development rights. If cleared, first audit all 46 recording
IDs, subject grouping, temporal alignment, annotation consistency, and action
counts, then decide whether the small corpus is appropriate only as a
mechanism pilot rather than a quality benchmark.

Machine record: [`action-verb-corpus-source-gate-20261201.json`](../../manifests/pretrained_reuse/action-verb-corpus-source-gate-20261201.json).
