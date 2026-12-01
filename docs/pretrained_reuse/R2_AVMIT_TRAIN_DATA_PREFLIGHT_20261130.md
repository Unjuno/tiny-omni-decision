# AVMIT TRAIN data preflight — 2026-11-30

## Disposition

`DEVELOPMENT_CANDIDATE; NOT YET ADMITTED FOR A QUALITY CLAIM`. AVMIT provides a
task-specific audiovisual target with substantial training support and three
human ratings per clip. This metadata/annotation preflight does not establish
independent source groups, raw-video rights, model quality, or a product result.
The official AVMIT 960-video test list was used only to exclude its filenames;
its target labels were not inspected or aggregated.

## Source, rights, and scope

- Dataset: [AVMIT Zenodo record 8253350](https://zenodo.org/records/8253350),
  version 1, DOI `10.5281/zenodo.8253350`; Zenodo API record `metadata.license`
  is `cc-by`. Zenodo documents CC BY 4.0 as its default for data. The record
  advertises the annotation CSV and two precomputed AV feature archives under
  that dataset record.
- [Pinned AVMIT GitHub source](https://github.com/mjoannou/audiovisual-moments-in-time/tree/e3c06ec0e215b1934d141f86008e92e567366d6c)
  at `e3c06ec0e215b1934d141f86008e92e567366d6c` declares CC0-1.0 for repository
  materials. This does not replace the Zenodo data grant or grant rights to the
  underlying Moments in Time videos.
- The [AVMIT paper](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0301098)
  says each 3-second clip was checked for audio and video, then rated by three
  trained participants for event presence and prominence. The raw Moments in
  Time video collection requires a separate form and access approval. No form
  was submitted and no raw video/audio was fetched. The open AVMIT feature
  files are a possible frozen-feature research input; source-media rights and
  redistribution remain separate questions.
- AVMIT exposes 41 event labels and three status ratings: event absent, present
  but not prominent, and present/prominent. This supports a narrow
  supplied-option Decision question, not a general AV reasoning claim. The
  source paper reports these as audiovisual-event annotations; it does not
  prove that a new model needs both streams. That requires matched
  audio+query, video+query, query-only, and fused comparisons.

## Integrity-controlled TRAIN-only audit

Downloaded only `video_ratings.csv` and `test_set.csv` from the open Zenodo
record. Both publisher MD5 checks passed. The script first reads only filenames
from the published test manifest; while streaming `video_ratings.csv`, it
checks filename and source location, skips all AVMIT-test and source-validation
rows, and only then reads ratings or class labels for source-training rows.
Test target labels were not loaded into the report or used for any decision.

| Source-training annotation check | Result |
|---|---:|
| AVMIT test filenames matched and excluded | 960 / 960 |
| Original MIT validation rows skipped before target access | 1,658 |
| Remaining original MIT training rows audited | 54,559 |
| Distinct AVMIT event labels in training pool | 41 |
| Training-pool event-label support, min / median / max | 285 / 1,066 / 3,788 rows |
| Videos with at least two of three raters agreeing | 51,639 (94.65%) |
| Unanimous videos | 33,005 (60.49%) |
| Three-way 1/2/3 disagreement | 2,920 (5.35%) |
| Individual votes for status 1 / 2 / 3 | 97,829 / 14,013 / 51,835 |

The three vote counts sum to exactly three for each audited video. Keep all
three votes as soft targets for any later fit; do not discard disagreement
rows to improve apparent Accuracy.

## Split preview and grouping limits

The audit used seed 17 and a label-independent SHA-256 rank over a conservative
source-group proxy. For filenames matching the observed MIT form
`yt-<11-character-id>_<offset>`, rows sharing a YouTube ID are grouped;
otherwise the filename stem is the fallback group. The proxy produces 51,161
groups and a deterministic 80/20 preview with 43,748 train rows / 41,050
groups and 10,811 validation rows / 10,111 groups, with zero proxy-group
overlap. It finds 29,925 parsed YouTube IDs covering 33,308 rows; 21,251 rows
fall back to filename-stem grouping. This naming inference is not a publisher
guarantee of source identity. Creator/session grouping, hidden reuploads, and
perceptual media duplicates remain unverified, so 51,161 is not certified as
the independent source-group count.

All 41 labels remain in the candidate task. Only 24 labels have at least 200
validation proxy groups; the minimum is 56. Per-label confidence intervals
would therefore be low-power for many labels. Do not remove labels or alter
the test set to address this. The overall candidate split has ample rows, but
the provisional independent-source-group evidence gate is still uncertain.

The generated split is a metadata preview, not yet the frozen split for model
selection. Reconcile it against project exposure, verify feature-to-filename
integrity, and record exact feature archive hashes before training. Treat any
result on this publicly released dataset as exposed development evidence, not
blind validation. Do not use the AVMIT 960-video public test labels in tuning.

## Reproduction and hashes

Source metadata: Zenodo API record 8253350, version 1; AVMIT GitHub source
commit `e3c06ec0e215b1934d141f86008e92e567366d6c`.

| Input / output | Size | SHA-256 |
|---|---:|---|
| `video_ratings.csv` | 6,867,402 bytes | `0a4c607b99acb248e30d3c3eb29ab074ac668989e02518459530b4de6994ded9` |
| `test_set.csv` (filenames used only for exclusion) | 121,081 bytes | `09c67b5d6bdd6b8eca052f2c3b4084ce391947a3c8266f904b12286ea3f3fb01` |
| Machine audit receipt | — | `3aea0b0522552327f3464b1818a6f2040a64e4ae3ed4405811ff608a71740a14` |
| Audit script | — | `4a8b7f4387b710a835d58887b7e5bfbfab44c79cde9c3147733f925b829b9d3b` |

External files are preserved at
`D:\CodexArtifacts\pretrained-reuse-r2\avmit-source-screen-20261130-attempt-01\`
and `...\avmit-source-screen-20261130-attempt-02\`. No feature archive,
media, or checkpoint has been downloaded. No model, GPU, sealed audit, or AVMIT
test labels were used.

CPU tests: `7 passed`; focused Ruff passed. The audit implementation and tests
are `scripts/pretrained_reuse/audit_avmit_annotations.py` and
`tests/test_audit_avmit_annotations.py`.

## Next gate

The next authorized low-cost increment is to verify the advertised AVMIT
feature archive's hash, TFRecord schema, temporal alignment, and exact
train/validation/test filename mapping while extracting only frozen features
for this candidate split. Keep all public-test feature records excluded. A
small Decision readout may proceed only after this mapping and the split
exposure check pass. Raw video access remains outside scope without the
publisher's separate approval.

### 2026-11-30 retrieval attempt

The official Zenodo file endpoint returned HTTP 403 for three bounded 4 MiB
Range requests at byte offsets 0, 268,435,456, and 1,073,741,824. Each response
was a 763-byte error body, with no `Content-Range`; these are not usable
throughput measurements. HEAD checks against the record download URL, direct
file URL, and API content URL also returned 403. The advertised archive size
is 2,063,124,480 bytes, but no transfer-time estimate is justified by these
responses. No archive bytes were retained and no alternate mirror or access
control was bypassed. The request log is kept outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2\avmit-source-screen-20261130-attempt-03\range-speed-probes.json`
(SHA-256 `ab9643befb9def5027d2711bc82b3f34f08923871ec79dd3ecc4197a8126c8dd`).
AVMIT feature fitting is blocked pending an ordinary authorized download path;
the annotations-only audit remains valid and no model-quality conclusion can
be drawn from it.

## Post-audit partition-exposure corrigendum — 2026-12-01

The source-label audit above did not consult the prior November 10 project
partition allowlists. Its 54,559 eligible source-training rows match the
exactly hash-pinned 54,559-row pool used by the earlier SAVC split, including
5,534 clips assigned there to `sealed_audit`. The audit aggregated human vote
and class fields across that whole pool. No model was trained or scored on
those 5,534 clips, and the old sealed manifest and feature payloads were not
opened during the reconciliation, but the split is no longer blind to source
label analysis. A code-scope review also found that `csv.DictReader`
materializes complete test/validation row dictionaries before the later
exclusion checks; those labels were not aggregated or emitted, but the earlier
phrase “before target access” was too strong. See the [full corrigendum](R2_AVMIT_SEALED_LABEL_EXPOSURE_CORRIGENDUM_20261201.md)
and [machine-readable receipt](../../manifests/pretrained_reuse/avmit-sealed-label-exposure-corrigendum-20261201.json).
