# Common Voice Japanese 27.0 source quality screen

**Screen date:** 2026-12-05  
**Disposition:** `CANDIDATE_PENDING_DATA_GROUP_AND_LABEL_AUDIT`  
**Scope:** Read-only source metadata review. No audio payload, model, evaluation corpus, or sealed audit was loaded.

## Why this source is being considered

Audio data quality is a first-order requirement for the Pretrained World Representation Reuse objective. Common Voice Japanese 27.0 offers a large Japanese read-speech pool with vote-derived clip status and a declared CC0-1.0 license. These characteristics make it a plausible source for a narrowly defined audio decision task, but do not by themselves establish a useful Decision benchmark or independent split.

## Pinned local metadata evidence

The existing metadata-only preflight is at `D:\CodexArtifacts\common-voice-ja-v27-public-metadata-preflight-20261204-attempt02`.

| Item | Value |
|---|---|
| Dataset ID / release | `cmu5xbhnf00fmnq07z9p3aa70` / Common Voice Scripted Speech 27.0 - Japanese |
| Locale / task | Japanese (`ja`) / ASR |
| Declared license | CC0-1.0 |
| Archive size | 15,417,014,005 bytes (about 14.36 GiB) |
| Publisher archive SHA-256 | `dba2e11b7b1365360a5f1f31a97cd83410760b9071734c0376d896428c299882` |
| Catalog response SHA-256 | `ae8faf560745ad4e9880916616ca77f064f0f83536a0de5c41029f8990be496a` |
| Croissant metadata SHA-256 | `5f9f89fb676eb153f195604321f1f342e69acd13148bc7c3869d3efe0e59e77a` |
| Receipt SHA-256 | `f40b674d64cdeb6c523027c5b1aae14dc3a260a6dae5d5ab4cfb536e496edec2` |
| Audio payload / terms / account submission | Not downloaded / not accepted / none |

The official [Mozilla Data Collective dataset card](https://mozilladatacollective.com/datasets/cmu5xbhnf00fmnq07z9p3aa70) reports 585,330 clips, 726.23 recorded hours (372.6 validated hours), 7,852 speakers overall, and 51,552 sentence texts. It reports 300,315 validated, 55,390 invalidated, and 229,625 other clips. Its publisher train/dev/test partitions contain 19,696 / 9,020 / 9,020 clips, respectively: 37,736 clips, or 12.6% of the validated pool. The page does not give speaker counts per partition. The metadata-only Croissant receipt likewise had no speaker-group counts; the total-speaker figure resolves only the overall count, not split independence.

The official [scripted-speech dataset specification](https://github.com/common-voice/cv-dataset/blob/65ca2460d5e686ea03902a932bbca09b322dc4b0/datasets/scripted-speech/README.md) documents hashed `client_id`, `sentence_id`, sentence text, and up/down votes. It defines `validated` as at least two validations with more up-votes than down-votes; `invalidated` as at least two down-votes or at least three tied votes; and `other` as insufficient votes. The [official Common Voice dataset documentation](https://common-voice.github.io/common-voice-docs/en/datasets/) states that train/dev/test are speaker-disjoint subsets of validated clips. CorporaCreator's release specification further says the splits are generated non-deterministically. This is a publisher-level design guarantee, not an independent audit of this Japanese release's TSVs; per-split counts and actual ID overlap remain unverified until exact metadata is legitimately available.

The dataset card also prohibits attempting to determine speaker identities and prohibits re-hosting or sharing the data. Any future split audit must use only pseudonymous IDs for grouping and must not infer real identities.

## Data-quality assessment

**Positive evidence:** a large pool; explicit vote-based validation states; hashed contributor IDs that can support pseudonymous group splitting; a declared CC0-1.0 license; and a published archive digest.

**Unresolved gates:**

1. Publisher documentation promises speaker-disjoint train/dev/test, but no Japanese v27 split counts or raw IDs were inspected here. If permitted access is later available, independently confirm zero `client_id`, sentence-ID, normalized-text, and exact-audio-hash overlap; record per-split speaker counts. Use only the official train records to construct project train/validation/sealed-audit partitions and keep publisher dev/test unopened.
2. Inspect vote distributions and clip-level integrity only after lawful payload access. Decide in advance whether only `validated` clips qualify; do not silently include `other` or `invalidated` clips.
3. Measure repeated sentence and sentence-source overlap. The card names multiple sentence origins; source provenance and cross-release duplication remain to be checked.
4. Establish a Decision task with objectively verifiable targets and hard controls. ASR transcripts alone do not imply 95%+ decision accuracy; do not market an ASR-derived probe as general audio understanding.
5. Check the pinned audio encoder's pretraining exposure against this Common Voice release. Until checked, contamination/exposure status is unknown.
6. A full archive is about 14.36 GiB, while C: currently has about 4.18 GiB free. Do not download it to C. Any acquisition requires a separate disk-budget and storage-path preflight; metadata review does not authorize bypassing any access gate.

## Access gate

The [official MDC API documentation](https://mozilladatacollective.com/api-reference) requires API credentials for authenticated access and states that dataset terms must be accepted before downloads. The official SDK likewise instructs users to read and agree to dataset-specific terms before accessing dataset content. No account, credential, or terms acceptance was used for this screen. Catalog/Croissant metadata alone is sufficient for this source screen but not for a row-level split, label, or audio audit.

## Decision

Keep this release as a **promising but unadmitted audio-data candidate**. Do not train or score a model on it yet. The official speaker-disjoint design is helpful, but independent split verification, label distribution, sentence/source overlap, model exposure, and task usefulness remain open. Because official content access requires credentials and term acceptance, no metadata or audio acquisition is performed in this screen. Admit a task only after permitted access is established and its targets, group-level split, label quality, exposure, and evaluation controls are fixed and recorded.

This screen is not a quality result, does not change any existing checkpoint, and does not make a claim about broad audio or multimodal performance.

## Correction note — 2026-12-05

The initial draft incorrectly said official documentation did not establish speaker disjointness. The official Common Voice dataset documentation explicitly says no speaker appears in more than one train/dev/test partition. The statement above now records that publisher guarantee separately from independent verification of the exact Japanese v27 payload. Per-split counts remain unavailable from the inspected public catalog/Croissant metadata. The official MDC API page also confirms terms acceptance is required for downloading; no such access was attempted.
