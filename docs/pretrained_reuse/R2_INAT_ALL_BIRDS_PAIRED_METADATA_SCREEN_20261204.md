# iNaturalist all-birds CC0 paired metadata screen — 2026-12-04

## Decision

**`SCREEN_ONLY_NOT_ADMITTED`. Do not acquire media or train on this cohort.** This metadata-only screen tested whether broadening the prior eight-species photo/audio candidate could provide enough independent species examples. It did not inspect media, evaluate model quality, or establish that both modalities are required.

## Frozen query and integrity

- Official API: `https://api.inaturalist.org/v1/observations`
- Query: `taxon_id=3` (Aves), `rank=species`, research-grade, photos and sounds present, and observation/photo/sound license filters all `cc0`; ascending observation ID; 200 rows per page.
- Retrieved 2026-12-03 21:43:06 UTC across 22 pages; page response SHA-256 values are in the receipt.
- All 4,283 reported rows were retrieved and the API's reported total stayed consistent across pages.
- Seed 17. Existing local observation/photo/sound/hashed-observer identities were excluded using a scan of 70 iNaturalist JSONL files. That inventory is incomplete and cannot prove global non-exposure.
- One deterministic record per observer/species; observer group assigned globally to train or validation. Reused photo/sound identities were rejected. Cross-split observation, photo, sound, and observer overlap were all zero.

A previous broad count-only query reported 4,437 rows without the explicit `rank=species` filter; it is not directly comparable to this 4,283-row species-only query.

## Support after exposure and grouping controls

| Stage | Records |
|---|---:|
| API species observations | 4,283 |
| Remain after local known-identity exclusion | 1,163 |
| After one-per-observer-per-species selection | 997 |
| Rejected for reused media identity | 1 |
| **Unique candidate records** | **996** |
| Train / validation | 819 / 177 |
| Independent observer groups, train / validation | 261 / 63 |
| Species represented in train / validation | 469 / 140 |
| Species with zero validation examples | 380 / 520 |
| Maximum validation examples for any species | 4 |
| Species with at least 5 validation examples | 0 / 520 |

The 63 independent validation observers are below the roadmap's provisional 200-group screen. Species-level validation support is much too sparse for reliable class-wise quality estimation. The same-observation species label may also be solved from the image alone or the audio alone; this cohort cannot test the proposed cross-modal shared latent, complementary evidence, or modality-specific auxiliary losses. Relabeling the task at family/order level would be a different task and would not increase the number of independent validation observers.

## Data and rights limits

The API metadata reports CC0 at observation, photo, and sound level, but this is not a complete per-asset rights audit. No media bytes were downloaded or opened, so there are no verified media hashes, human correspondence checks, or perceptual duplicate checks. Local exposure review is incomplete.

## Reproduction

The machine receipt records all API page hashes, query filters, split counts, overlap counts, and output hashes. Sanitized candidate manifests remain outside Git under `D:\CodexArtifacts\inat-av-allbirds-screen-20261204-attempt01`; raw API pages, usernames, coordinates, URLs, and media payloads are not committed.

- Train manifest SHA-256: `55c739bfb39c7ca7bc7c1542fd2b5373b15f1d6f456d0341fa08f8777c05872e`
- Validation manifest SHA-256: `2f8ad40657b98e9df09ee40ee753b45b87af89960f174d7272dcd5f81b0eb0d9`
- Screening script SHA-256: `58429db667b3be7e11fd10177cf81c63cbb89f7fa88ab69506cd580211c144fd`
- Unit-test SHA-256: `adaffa39abe9ae60ea7c3b02e4af03442546022bc379de360d67c0c331f517eb`

The next data gate is still a rights-cleared source with materially stronger independent validation coverage, human-verified labels, and a task whose target requires the intended input streams. Do not compensate for these data limits by adding branches, auxiliary losses, or training steps.
