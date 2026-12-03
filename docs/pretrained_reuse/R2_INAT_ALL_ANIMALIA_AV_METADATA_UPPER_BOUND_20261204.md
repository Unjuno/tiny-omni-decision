# iNaturalist all-Animalia AV metadata upper bound — 2026-12-04

## Decision

**Upper bound only; not admitted for training or evaluation.** The query covered 5,304 research-grade species observations with observation, photo, and sound licenses filtered to CC0. It yielded 3,610 selected rows (2,694 train / 916 validation) across 1,209 taxa after observer/species deduplication and reused media identity checks. The split is grouped by observer and has zero train/validation overlap for observation, photo, sound, and observer-group identities.

This run deliberately supplied **no existing-corpus exposure roots**. It is an optimistic upper bound, not a valid fresh-data cohort. It did not inspect or download media, verify photo/audio correspondence, assess per-asset rights beyond API metadata, or train/evaluate a model. The API snapshot was consistent across 27 pages.

## Data support

| Minimum validation examples per taxon | Taxa |
| ---: | ---: |
| 2 | 174 |
| 5 | 35 |
| 10 | 3 |
| 20 | 0 |

There are 916 validation rows overall, but support is spread across 1,209 taxa. This does not provide deep class-wise validation. Even with enough rows, predicting the species from either the image or the sound alone may solve the label; the data does not establish that both inputs are required or test complementary fusion. The metadata counts therefore do not justify adding modality-specific branches/losses or training.

## Reproduction and limits

The machine-readable receipt is `manifests/pretrained_reuse/inat-all-animalia-cc0-av-upper-bound-20261204-attempt01.json`. It records the exact API filters, per-page response hashes, source commit, split hashes, and explicit empty exposure scan. Sanitized candidate manifests and full API response summary remain outside Git under `D:\CodexArtifacts\inat-av-all-animalia-support-upper-bound-20261204-attempt01`.

The next data gate needs a rights-cleared task with adequate independent per-class validation, an exposure audit against the complete permitted corpus inventory, media integrity checks, human label/correspondence review, and evidence that the target depends on the intended modalities. Do not use this upper-bound result to claim data readiness.
