# ADL audio/sensor source reconciliation — 2026-12-01

## Decision

Keep this dataset **not admitted for a model-quality experiment**. It supports a narrowly scoped, development-only audio/environmental-sensor activity-recognition question, but not the project's multimodal Decision quality gate. Do not treat its roughly 43,000 device records as 43,000 independent activities: the inventory resolves them to 8,615 underlying activity trials from 14 people in one kitchen/dining-room environment. A participant-disjoint split leaves only two validation people, and one class (`00_no-activity`) cannot be assigned without inventing a recording identity. There is no video.

This reconciliation is data-integrity work only. It reads the previously acquired source archives and their metadata; it does not load waveform arrays, extract model features, fit a model, score predictions, or access a sealed audit.

## Pinned source and local integrity

- Zenodo record: [7937591](https://zenodo.org/records/7937591), DOI `10.5281/zenodo.7937591`.
- The retained record snapshot at `C:/CodexArtifacts/adl-audio-sensor-source-screen-20261124-attempt-01/zenodo-record.json` reports `CC-BY-4.0`. Its SHA-256 is `7a84948e27d6193084973fde5743b591dc0e1b2eb8e633729e929d30684c356a`.
- The 25 activity ZIPs total 4,572,316,824 bytes. Their publisher MD5s match the retained download receipt; local SHA-256 values are recorded in `archive-hash-recheck.json` (SHA-256 `6f829ed5dd0189346b6e1c1eccf121e271ad3f73f9286064c22720bb10c491ac`). The receipt SHA-256 is `e485cc5be38326529c038a6fcfade27f7fd18eaa2e9e8952cd9af15c1c3d621d`.
- All 125 HDF5 metadata members (five sensor devices × 25 activities) were inventoried; the inventory SHA-256 is `ddd9b982fa0ad74d98638812a042c1daa0e2402a02c84023ef371eba8964ebcf`.
- The deterministic participant split was recomputed from the preregistered seed-17 rule. Its canonical LF protocol SHA-256 is `9c301d4a3acc37711d25943e7165533410bb3297630eef19c7f6431d2daaf5f8`; the checked-out Windows CRLF copy hashes differently (`b1f5731e9be5b7174b192650e9a79da05be573051faa06f29cfe2b448d97115c`) but normalizes byte-for-byte to the canonical LF hash. The protocol has not been edited by this reconciliation.

## Data and split findings

The complete inventory contains 8,615 unique participant/activity/trial events: 6,412 train, 1,972 validation, and 231 unassigned. The fixed split assigns 12 participants to train (`1,2,4,7,8,9,10,12,14,15,16,17`) and two to validation (`0,13`), with no participant overlap. For each activity, the five devices have identical participant/trial ID sets; this checks record identity, not physical clock synchronization.

Twenty-four of 25 activity classes have events from both partitions. The 231 `00_no-activity` rows carry source participant ID `999`, meaning no participant; the preregistered protocol correctly leaves them unassigned. Sparse classes include `14_sweep` (9 events), `11_typing` (14), and `15_vacuum-cleaning` (14). Validation support for these classes is too small for credible per-class quality claims.

Stored timestamps and measured sensor-rate metadata do not establish physical synchronization or recording-session independence. The source has one environment and no video. The validation population is two people, far below the roadmap's provisional independent-group quality floor. A model fit would therefore be a weak, narrow development probe and cannot resolve the project's central data-quality question; it is not justified as the next use of compute.

## Provenance and limits

The complete archive acquisition already existed at `C:/CodexArtifacts/adl-audio-sensor-source-screen-20261124-attempt-01/`; no second full download was needed. A redundant 2026-12-01 partial transfer was stopped after this was discovered and left outside the repository. Existing branches, checkpoints, and the live GPU process were not modified.

This reconciles the 2026-10-29 source screen's then-accurate `no archive acquired / license unresolved` status with the later retained acquisition and record snapshot. It supersedes only those present-tense acquisition/license details; it does not change the earlier split or quality conclusion. External artifacts remain outside Git and are identified by the hashes above.

## Next data action

Prioritize source admission for a naturally collected audiovisual or sensor/video Decision dataset with rights suitable for the intended product, verified independent source groups, answer labels that require the proposed input streams, and enough held-out groups. The AVMIT train-data preflight is currently a more promising scale lead (54,559 candidate rows and 10,111 proxy development groups), but underlying source independence, raw-media rights, and feature-archive retrieval remain unresolved. Clear those gates before fitting. Do not substitute synthetic labels or add architecture capacity to compensate for inadequate data.
