# Snapshot Serengeti site metadata screen — 2026-12-06

## Decision

`METADATA_SCREEN_ONLY; NOT_ADMITTED_FOR_FIT`. The operation-date metadata
supports a camera-site grouped split: 225 stable site IDs are represented by
1,128 valid-camera intervals. Almost every site pair has at least one temporal
overlap, so a time-only split would leak site identity. This screen does not
establish per-task label support, media rights for model training, pretrained
encoder overlap, or a useful evaluation size. No labels, image URLs, or images
were read. No model was trained.

The source can support an image/video multi-output task in principle (species,
count, behavior, young), but those targets have different evidence quality:
volunteer consensus is not equivalent to independent expert ground truth, and
the paper's expert-reviewed subset is small. The source is not a synchronized
audio/video/sensor corpus. It should not be used to claim general multimodal
Omni quality.

## Pinned source and handling

- Dataset: [Dryad DOI 10.5061/dryad.5pt92](https://doi.org/10.5061/dryad.5pt92),
  version published 2016-05-12.
- File inspected: `search_effort.csv` only (30,485 bytes).
- Dryad API MD5: `27cb42f3feaa0642b17cbde24ba15fbd`; downloaded from the
  matching Zenodo record `5026386` because Dryad's API download returned 401
  and its browser-linked route returned an anti-bot validation page. The
  Zenodo record has the same Dryad DOI and exact publisher MD5.
- Local SHA-256:
  `9010ae2ca6b3b9e67d7f49e9c0075301654be23d5a5f1cc7909ee72207a98e71`.
- The CSV is retained outside Git at
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\search_effort.csv`.
- No other Dryad files were downloaded. An anti-bot HTML response at the
  expected CSV path was removed before retrieving the hash-matching Zenodo
  file.

The Dryad/Nature metadata are described as CC0. This applies to metadata and
does not by itself establish rights to the photographs. The Snapshot
Serengeti project identifies its images as CC BY 4.0, but source-level
attribution, terms, and product/model-training permission still need to be
recorded before media acquisition or fitting. The related DrivenData rules
also limit competition data to competition purposes; those competition
assets must not be reused as a shortcut.

## Measured site and time support

The pinned `search_effort.csv` contains:

| Measure | Result |
| --- | ---: |
| Valid camera operation intervals | 1,128 |
| Unique Site IDs | 225 |
| Date range | 2010-07-16 to 2013-05-19 |
| Unique start/end interval pairs | 1,005 |
| Exact duplicate intervals within a site | 0 |
| Intervals shorter than 7 elapsed days | 98 |
| Site pairs with any overlapping active dates | 24,287 / 25,200 |

This makes random image/sequence splits and date-only splits unacceptable.
Any later split must keep every image sequence and all targets from one Site
ID together. Spatial-neighbor grouping may be needed as well, but this file
does not include coordinates, so its adequacy cannot yet be assessed.

## Prior exposure and data quality

The DrivenData `Hakuna Ma-data` competition documents public training data
covering seasons 1–10, with a Season 10 public test and Season 11 private
evaluation. The original Dryad package is the earlier season subset, so it is
known-public/competition-exposed data, not a sealed audit. Do not report a
holdout from this source as blind. Repo history and the active CodexArtifacts
scan found no earlier Snapshot Serengeti project artifact; general pretrained
corpus exposure remains `UNKNOWN`.

The source paper reports 4,149 expert-reviewed capture events, while the
larger consensus dataset uses volunteer plurality. Before any fit, inspect
only the permitted training labels and image assets to measure class support,
consensus uncertainty, blank/ambiguous cases, behavior-label semantics, and
sequence/site duplicates. Do not choose a subset based on held-out labels.

## Gate status

- Metadata rights: CC0 for metadata; confirmed for the metadata record.
- Image rights and product-directed training: not fully cleared at source
  level; no media acquired.
- Site grouping: supported by the 225 Site IDs; geographic buffer still
  unknown.
- Time-only split: rejected because 96.4% of all site pairs overlap in time.
- Task target validity and class balance: `UNKNOWN`; labels not inspected.
- Prior benchmark exposure: known public competition use; not a sealed source.
- Pretrained encoder overlap: `UNKNOWN`.
- Fit admission: false.

## Reproduction

The audit code is `scripts/audit_snapshot_serengeti_search_effort.py`. It
requires the pinned source MD5 by default and reads only Site ID and operation
dates. CPU tests are in `tests/test_audit_snapshot_serengeti_search_effort.py`.

```powershell
python scripts/audit_snapshot_serengeti_search_effort.py `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\search_effort.csv `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\summary.json
```
