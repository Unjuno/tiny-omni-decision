# Open Images V7: Selected-Class Metadata Audit

Date: 2026-12-01 (Asia/Tokyo)
Purpose: data-quality and potential task-coverage triage for pretrained representation reuse. This is metadata-only; no pixels or test split were accessed.

## Inputs and reproducibility

Source: official Open Images V7 metadata and human image-level labels. Files are pinned by SHA-256:

| File | Bytes | SHA-256 |
|---|---:|---|
| `oidv7-train-annotations-human-imagelabels.csv` | 2,735,816,020 | `0237E1E4080291B959CEB99484A8F2D723AEEB7D15B2ADF60337F2C027174116` |
| `train-images-boxable-with-rotation.csv` | 638,407,721 | `05F3D68DBBB03728D1A37E51479F4F35C062B871E1A6CAE8C4CEFBE0E0C80ED0` |
| `validation-images-with-rotation.csv` | 15,245,485 | `ED93A0E121FE345EFFDFC7359B848DBC64A1FF6778C8C73563157CB500B33A17` |

The checked-in audit script uses seed 17 and deterministically assigns each AuthorProfileURL to an 80/20 train/development split. It retains only explicit human `verification`/`crowdsource-verification` confidence 0/1 labels; missing labels never become negatives. It excludes authors overlapping official validation metadata, exact duplicate OriginalMD5 groups, conflicting votes, missing authors, and license values outside the reviewed allowlist. It found zero cross-split ImageID and OriginalMD5 overlap. The official validation file was used only for author and media-identity checks, not labels. The publisher test split and all pixels were untouched. It counted 15 available target classes; “ball” was unavailable by exact class name.

Result JSON: [open-images-selected-class-metadata-audit-20261201.json](../../manifests/pretrained_reuse/open-images-selected-class-metadata-audit-20261201.json)
SHA-256: `B9A0420B16AF6E3D87E601146A080C492E2D5F92E874E655BBB04149E7A4C522`

## Coverage observed

Counts below are image counts after the metadata filters and author-group split. They are not model accuracy results. Classes are multi-label, so counts must not be summed to estimate unique images.

| Class | Train positive | Train negative | Dev positive | Dev negative |
|---|---:|---:|---:|---:|
| Apple | 210 | 103 | 62 | 29 |
| Traffic light | 424 | 183 | 100 | 44 |
| Bicycle | 4,629 | 3,914 | 1,222 | 986 |
| Bus | 1,586 | 1,817 | 449 | 472 |
| Laptop | 3,380 | 3,246 | 886 | 966 |
| Person | 167,415 | 5,740 | 42,543 | 1,582 |
| Chair | 9,634 | 1,172 | 2,662 | 327 |
| Cat | 2,408 | 1,078 | 698 | 313 |
| Bottle | 4,491 | 1,668 | 1,114 | 421 |
| Mobile phone | 857 | 161 | 203 | 48 |
| Tree | 62,177 | 19,357 | 15,947 | 5,034 |
| Truck | 1,168 | 259 | 242 | 86 |
| Banana | 149 | 114 | 45 | 33 |
| Dog | 3,619 | 2,719 | 995 | 739 |
| Car | 12,655 | 5,869 | 3,249 | 1,569 |

The source has 1,743,042 train metadata rows / 77,023 authors and 41,620 official validation rows / 17,527 authors. Publisher train and validation metadata share 16,232 authors, which we excluded; ImageID and OriginalMD5 overlaps were both zero. All train metadata rows declare CC BY 2.0 and contain OriginalMD5; this scan found no repeated train hashes. Of 5,222,639 selected human binary label rows, 1,720,235 joined to train metadata. Excluding 1,314,967 pairs from overlapping authors left 405,268 candidate image-label pairs; no conflict, duplicate, media-identity, or disallowed-license pair remained.

## Interpretation and gates still open

This evidence supports that the source has enough label volume for a small image Decision task, with useful positives and explicit negatives for many common classes. It also shows severe class imbalance for some classes (for example person and tree), so evaluation should be class-balanced/macro-reported and negatives should remain explicitly verified. Missing labels must never be treated as negatives.

This audit does **not** authorize ingestion or training. Open Images states that its metadata license is not a warranty for each image; per-image rights verification is still required before media use. No image pixels were downloaded and no perceptual duplicate scan was done. Also, the prior Open Images probe ignored zeroed/deranged image features, so any future fit needs image-removed, metadata-only, and perturbation controls. These labels support only image-level class presence, not general reasoning or multimodal fusion. Any admitted dataset needs a task-specific frozen split, a rights review, and a separate Decision benchmark.

Official references:
- https://storage.googleapis.com/openimages/web/download_v7.html
- https://storage.googleapis.com/openimages/web/factsfigures_v7.html
