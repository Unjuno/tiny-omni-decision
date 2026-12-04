# ToCaDa audio/video source and task screen — 2026-12-04

## Decision

**Do not admit ToCaDa as an R2 quality or fusion cohort.** The official Zenodo v2.0.0 record states that the release contains two sets of synchronized camera videos for two scripted scenarios (25 views in F1 and 24 in F2), performed by about 20 actors, plus audio and visual annotations. The camera files are multiple views of shared scenario content; they are not independent evaluation groups. The annotation release exposes no actor IDs with which to make a participant-disjoint split, and no official train/validation/test split was identified.

The task is potentially relevant: audio annotations mark sound categories and time spans, while video annotations track visible objects. Yet the machine-readable `audioObj` cross-reference appears in only two video annotation files, both from scenario F1. Across those files there are 11 audio-object intervals: eight IDs match a visual-object ID, one has an empty ID, and two IDs do not resolve within that file's visual tracks. Most annotated clips therefore do not provide a reliable audio-source-to-visible-object target. The F2 audio annotations also contain 557 raw rows, of which 555 have non-reversed time intervals; two rows have end times earlier than start times. Counting camera files or annotation rows as independent samples would overstate support and leak shared scenario content.

## Rights and access

The official Zenodo API pins record `3697806`, DOI `10.5281/zenodo.3697806`, version `2.0.0`, with record license `CC-BY-4.0`. The publisher states that faces and vehicle plates were blurred. The candidate is still not admitted for fitting or quality selection because its group and target gates fail; this source screen does not establish additional participant-consent terms beyond the record metadata.

Only the four small annotation archives (total 403,289 bytes) and the Zenodo API metadata were downloaded. Their publisher MD5 values match the API record, and SHA-256 values are recorded in the receipt. **No video or audio media was downloaded or opened.** No model, pretrained feature, split selection, fit, or quality evaluation was run.

## Annotation counts

| Scenario | Audio annotation files | Raw audio rows | Valid intervals | Reversed intervals | Video annotation files | Tracked visual objects | Camera IDs present in both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 24 | 356 | 356 | 0 | 25 | 412 | 24 |
| F2 | 24 | 557 | 555 | 2 | 24 | 633 | 24 |

The two scenarios are the independent grouping units available from this release. The annotation package has no actor identity table, so an actor-disjoint split cannot be constructed. The one F1 camera without audio annotations and the two scenarios also make a strong grouped train/validation estimate impractical.

## Reproduction

- Official record: [Zenodo 3697806](https://zenodo.org/records/3697806)
- Publisher paper: [Toulouse Campus Surveillance Dataset: scenarios, soundtracks, synchronized videos with overlapping and disjoint views](https://doi.org/10.1145/3204949.3208133)
- Machine-readable receipt: `manifests/pretrained_reuse/tocada-source-task-screen-20261204.json`
- API metadata and the verified annotation archives are outside Git under `D:\CodexArtifacts\tocada-zenodo-metadata-screen-20261204-attempt01`.

This screen does not reject ToCaDa for software smoke testing; it rejects its use as independent model-quality evidence. The next R2 data gate remains a dataset with several independent source groups, verified labels, and enough correctly linked examples to compare each unimodal path against the joint path without leakage. The annotation counts are raw metadata counts, not adjudicated labels or model-quality evidence.
