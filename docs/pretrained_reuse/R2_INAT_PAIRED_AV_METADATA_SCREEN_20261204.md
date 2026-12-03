# iNaturalist paired audio-image metadata screen (2026-12-04)

## Result

**Status: screen only; not admitted for fitting or quality evaluation.** This was a metadata-only candidate search for taxon classification from same-observation bird image/audio pairs. The target is the observation-level species label; either image or audio may be sufficient, so this is not a both-required multimodal Decision task and cannot establish cross-modal complementarity or justify modality-specific auxiliary losses. No media payload was downloaded or inspected, no model was trained/evaluated, and no quality claim is made.

The earlier three-row iNaturalist runtime pilot is already present in prior local feature/prediction artifacts (two train and one validation observation), so those records are exposed development data and are excluded. This screen selected eight different taxa before looking at model metrics. A local scan covered 68 iNaturalist JSONL files, but that inventory is incomplete and cannot establish global non-exposure.

## Frozen screen definition

- Source API: `https://api.inaturalist.org/v1/observations`
- Retrieval time: 2026-12-03 20:57:51 UTC
- Filters: research-grade observations with both photos and sounds; observation, photo, and sound license fields all `cc0`; sorted by observation ID ascending.
- Seed: 17. Split by a global SHA-256 observer-group 80/20 threshold; one record per observer per species, with deterministic hash tie-break.
- Selection: eight highest-count taxa from the metadata-only count screen outside the prior eight-species cohort, fixed before model metrics.
- Sanitization: usernames and coordinates were not retained in the candidate manifests; observer identities were represented by hashes.

The API's license fields are source metadata, not a substitute for a separate rights review of each asset and intended use.

## Candidate counts

| Taxon | Train | Validation |
|---|---:|---:|
| Agelaius phoeniceus | 41 | 9 |
| Corvus brachyrhynchos | 27 | 9 |
| Sturnus vulgaris | 30 | 8 |
| Corvus ossifragus | 20 | 5 |
| Melospiza melodia | 22 | 7 |
| Corvus corax | 25 | 6 |
| Grus grus | 11 | 2 |
| Mimus polyglottos | 25 | 5 |
| **Total** | **201** | **51** |

Across train/validation, observation, photo, sound, and hashed observer-group identity overlap were each zero in this metadata snapshot. This does not test perceptual duplicates or media bytes. Validation support of 2–9 observations per class is inadequate for a stable class-wise quality estimate.

## Admission gates still open

1. Obtain adequate independent-group support in every class; do not duplicate examples to fill the gap.
2. Perform a blinded human check that each paired photo and recording actually depict/sound like the assigned taxon.
3. Complete the historical exposure audit; the 68-file scan is explicitly incomplete.
4. For the proposed multi-branch/shared-latent experiment, first admit a task where each modality-specific output has a valid, independently reviewed target and where a pre-registered single-modality ablation demonstrates that the joint task actually requires cross-modal information.
5. If the candidate is reconsidered, acquire only after rights review and verify media type, content, and exact media hashes; then rerun identity/split gates.
6. Define a task-faithful supplied-option Decision evaluation and freeze its split before fitting.

Until these pass, do not train on this cohort, use it for validation, or treat it as an audit set. Prefer new, rights-cleared, grouped records with adequate independent validation support. Dataset quality and label validity are the current gating issues; adding branches, losses, or cross-attention cannot repair weak or exposed labels.

## Reproduction receipt

- Train manifest SHA-256: `3cd061bab344baab72f123782cb39f660ce2b23f114098783ebfaf4af114c601`
- Validation manifest SHA-256: `3f13ccffb156307c67fc1f750b3a69b04b8a4113a1e024697371d7d011b5c426`
- Screen script SHA-256: `30eaf102af17745697d7d152d89116e332a23629bd57431ee6210dcdbc059e60` (see machine receipt for canonical hash)
- API response hashes, exact taxon IDs, filters, and per-class counts are in [the machine receipt](../../manifests/pretrained_reuse/inat-paired-av-metadata-screen-20261204-attempt01.json).
- Private candidate rows and API response payloads remain outside Git under `D:\CodexArtifacts\inat-av-cohort-metadata-screen-20261204-attempt-01`; they are not part of this report or receipt.

A follow-up test found that an uppercase `.JPG` URL suffix was rejected by the media URL parser even though supported image decoding is case-insensitive. The isolated branch changes the suffix regex to case-insensitive and adds a regression test. This parser fix does not change the cohort's admission status.
