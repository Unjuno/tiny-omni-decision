# AVCaps audio–visual source and task screen — 2026-12-07

## Decision

`PROMISING_MODALITY_SPECIFIC_LABELS; NOT_ADMITTED_PENDING_ASSET_RIGHTS_AND_GROUP_SPLIT`.
AVCaps is a promising data-first candidate for studying audio-only, visual-only,
and joint audio–visual supervision on the same clips. The official record and
paper do not establish item-level source licenses or uploader-disjoint splits
for the deposited clips. Its published random clip split must not be treated
as an independent source split. Do not fit a model or download video archives
until those gates are resolved.

## Pinned source evidence

- Dataset record: [Zenodo DOI 10.5281/zenodo.14536325](https://doi.org/10.5281/zenodo.14536325), version v1, published 2024-12-20; record metadata declares CC BY 4.0.
- Paper: [AVCaps: An Audio-Visual Dataset With Modality-Specific Captions](https://cris.tuni.fi/portalfiles/portal/151635043/AVCaps_An_Audio-Visual_Dataset_With_Modality-Specific_Captions.pdf), DOI 10.1109/ACCESS.2025.3587333.
- The authors say videos were selected from VidOR, which they describe as Creative Commons-licensed, and selected clips were intended to be reusable and redistributable. That statement does not enumerate the license variant for each underlying Flickr/YFCC asset. The Zenodo record's CC BY 4.0 declaration is not by itself proof that third-party media inside the archives are relicensed under CC BY 4.0.
- [VidOR's official project page](https://xdshang.github.io/docs/vidor.html) identifies `video_id` as an ID in YFCC100M and provides a `video_hash`; it does not provide an uploader-group split for AVCaps. The paper describes an approximately 80/10/10 random clip split (1,661/200/200), not a user/uploader split.
- The [Multimedia Commons YFCC100M core-data page](https://multimediacommons.wordpress.com/yfcc100m-core-dataset/) says per-media licenses are in the YFCC metadata, but the metadata archive is about 15 GB compressed, access is subject to a Webscope license agreement, and the page currently says Webscope is not offering access. The [public browser page](https://multimediacommons.wordpress.com/yfcc100m-browser/) advertises query-and-export of matching metadata; its linked `www.yfcc100m.org` currently resolves to a domain-for-sale page, and a local metadata-only request to the alternate `search.mmcommons.org` endpoint timed out. These failures do not establish that every browser route is permanently unavailable; they do mean this screen could not verify the IDs. No Webscope agreement was accepted and no YFCC archive was fetched.
- The local C: reserve is below 2 GiB, while the official YFCC archive is listed at about 15 GB compressed. A bulk copy to D: would also conflict with the current C-first storage direction. Do not fetch the archive unless a much smaller query export can be obtained and the storage/terms gate is resolved.
- The train captions file from the official Zenodo record is the only data file inspected. It is 1,586,387 bytes, publisher MD5 `d9103cd694e4d170a3522e948afdcce6`, local SHA-256 `583ceb03a913d53e9483fcd1912783b5fa004fbeff35ec093a5190b2c2ac16ba`. Its file-order ID digest is `152b4205a3930213066f72951fa0be79c12cfc63ff8850f5948fb4b8d503529e`.
- The aggregate contains counts only (no caption text): `D:\CodexArtifacts\pretrained-reuse-r2-local\avcaps-train-label-preflight-20261207-attempt-01\aggregate.json`, SHA-256 `7fd86ff4628d0f012df1aaa100da32b370a85cf4625757d22ed7c531c2963a31`.

## TRAIN-only data quality observations

- 1,661 records have 1,661 unique video IDs. IDs have 10 or 11 decimal digits; their exact YFCC metadata join was not established in this screen.
- Human-crowdsourced captions: audio 4,719 (4,445 normalized unique), visual 6,077 (5,807 normalized unique), and audio–visual 6,185 (5,974 normalized unique). There are 1–5 captions per clip in each group.
- Generated audio–visual captions: 4,983, exactly three per clip and 4,982 normalized unique. These are GPT-generated from the crowdsourced captions, not independent human judgments.
- All records had the four expected caption arrays; no empty or non-string captions were found. This is a structural check, not a claim that every caption is factually correct.
- The paper reports manual relevance screening, but also reports that GPT-3.5 correction sometimes changed context; crowdsourced audio–visual descriptions can emphasize visual information. The generated balanced targets may be useful as auxiliary supervision, but cannot substitute for independently verified labels.

## Potential use and limits

AVCaps could test whether separate audio-caption, visual-caption, and joint-caption objectives encourage useful modality-specific representations. It is primarily a captioning/retrieval resource, not a decision benchmark with unique categorical answers. Several captions can be valid for one clip, so converting each clip into a single-target multiple-choice example would create label noise. A future task should use multi-positive scoring or carefully authored, independently checked options; it must include audio-only, video-only, joint, shuffled-modality, and missing-modality controls.

This dataset cannot alone show that a joint decision requires both modalities, and its caption metrics cannot support the project's 95–98% task-specific decision target. The shared-latent/multiple-head proposal is therefore not yet justified as a training change. First secure sound, group-independent examples and a fixed task contract; then compare frozen-feature branches with separate losses against the existing Path A baseline.

## Admission gates

1. Obtain an authorized, bounded YFCC metadata query/export for all candidate `video_id`s, then recover uploader/source group and exact original license. Exclude assets whose license does not permit the intended use; do not infer permissions from a dataset-level CC label. Do not accept Webscope terms on the user's behalf.
2. Establish an uploader/source-disjoint train/validation/audit partition from eligible TRAIN records. The public 200-record validation/test splits are not a sealed audit and were not loaded here.
3. Audit caption correctness and modality specificity on a documented sample; separately mark human, GPT-3.5-corrected, and GPT-4o-generated targets.
4. Define a multi-positive decision/retrieval task and leakage-resistant distractors before any fitting. Keep all annotations for each video in one split.
5. Confirm rights-compatible storage and artifact policy before downloading any media.

This screen used TRAIN captions metadata only. It did not download or inspect video/audio media, validation/test caption files, model weights, checkpoints, or sealed-audit data. It started no GPU job and changed no existing experiment.
