# iNaturalist paired Animalia taxonomy support audit — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`. The frozen paired image/audio
candidate has a plausible three- or four-way **broad biological class** target,
but fine-grained labels remain sparse and the four-class validation support is
uneven. This is metadata support evidence only. It is not an accuracy result,
does not establish that both modalities help, and does not clear the incomplete
historical-exposure audit. No media, model, feature cache, GPU, test set, or
sealed audit was opened.

## Frozen input data and reproducible aggregation

- Source: the Dec 4 iNaturalist Research Grade Animalia candidate, filtered for
  CC0 observation, photo, and sound licenses; one observation per
  observer/species; deterministic global observer-grouped 80/20 split.
- Existing frozen train manifest SHA-256:
  `690b3abb3bfdbf811f6bba2cd43aca243de66454a208eb5fb0ffea41eac0dc34`.
- Existing frozen validation manifest SHA-256:
  `cbcd44632f7cf092f06bcca5bde5ce6c63c51b50524d9425f374d0dc0bf51452`.
- Existing candidate summary SHA-256:
  `d3faa736622e02396b291639bd67efe267a634cbb16a1979c24101bcc7a88982`.
- The source summary reports 5,304 API rows, 5,291 rows after known local
  identity exclusion, then 3,610 observer/species-deduplicated rows: 2,694
  train and 916 validation. It reports zero train/validation overlap by
  observation, observer-group hash, photo ID, and sound ID.
- There are 509 unique observer-group hashes in train and 129 in validation.
  All 3,610 rows resolve to an iNaturalist taxon with class, order, and family
  metadata. The taxonomy API response snapshot is at
  `C:\CodexArtifacts\inat-animalia-taxonomy-support-20261205-attempt01\taxa.jsonl`
  (SHA-256 `cc93341a60312a471109880e5fd8f54eff60430eaf87f8445d35ef074e7c2d44`).
  Per-request response hashes and the exact train/validation input hashes are
  in `retrieval-receipts.json` (SHA-256
  `cd9c519a664e56f31fc889eecd11853e229830ed97587e6768ba6205c256aabb`).
- Aggregation is implemented in
  [`audit_inat_taxonomic_support.py`](../../scripts/pretrained_reuse/audit_inat_taxonomic_support.py).
  It preserves all rows, maps each observation to its taxonomy ancestor,
  counts **unique observer groups** as well as rows, validates observer
  disjointness, and hashes every input. The saved summary is at
  `C:\CodexArtifacts\inat-animalia-taxonomy-support-20261205-attempt01\summary.json`.

## Independent-group support by taxonomic rank

Counts below are `unique train observer groups / unique validation observer
groups`; row counts are also retained in the external summary.

| Rank | Labels in source | Labels with ≥5 groups in both splits | ≥10 in both | ≥20 in both |
|---|---:|---:|---:|---:|
| Class | 8 | 4 | 4 | 3 |
| Order | 48 | 18 | 10 | 3 |
| Family | 196 | 41 | 19 | 5 |

For the broad class labels, support is:

| Class | Train groups | Validation groups | Train rows | Validation rows |
|---|---:|---:|---:|---:|
| Aves | 452 | 114 | 2,299 | 784 |
| Mammalia | 62 | 21 | 99 | 45 |
| Insecta | 65 | 20 | 169 | 53 |
| Amphibia | 69 | 17 | 119 | 31 |
| Reptilia | 5 | 2 | 5 | 2 |
| Malacostraca | 2 | 0 | 2 | 0 |
| Gastropoda | 1 | 0 | 1 | 0 |
| Arachnida | 0 | 1 | 0 | 1 |

The four better-supported classes offer 17–114 validation observers, but the
split is highly imbalanced toward birds. The weaker classes cannot be silently
dropped and the remaining examples cannot be described as a balanced broad
Animalia benchmark. Higher-level aggregation increases counts but changes the
task semantics; it does not create new independent recordings.

## Data-quality gates still open

1. **Historical exposure:** the expanded local inventory audit found direct
   media/feature-record overlap with **23 observation IDs and 16 photo IDs**.
   Across all prior metadata screens and corpus manifests, **1,367 observation,
   1,352 photo, and 1,303 sound IDs** from this candidate had already appeared
   in local iNaturalist JSONL records. The latter counts indicate prior
   metadata-screen exposure, not model training or evaluation. The original
   Dec 4 metadata screen reported scanning zero JSONL files; its recorded
   5,291 post-filter rows cannot be treated as a historical non-exposure
   guarantee. Keep this frozen candidate out of fitting/selection until the
   direct-overlap IDs are excluded and item-level grouping is checked. Future
   sealed data must be generated against a complete, hash-bound identity index.
2. **Paired-label observability:** CC0 license fields are metadata claims from
   the API. Actual file hashes, decode success, and a blinded paired
   photo/audio correspondence review have not been performed.
3. **Task validity:** the iNaturalist taxon label applies to the observation.
   The photo and sound share its observation ID, but this alone does not prove
   that each asset visibly/audibly supports that taxon or that joint input is
   better than either modality alone.
4. **Evaluation power:** four broad classes have ≥10 validation groups each;
   only three have ≥20. The source remains development material, not a blind
   assessment set. The validation IDs and ordering are frozen; do not redesign
   this split after seeing model outputs.
5. **Pretraining overlap:** exact overlap between public iNaturalist media and
   the pretrained encoders' corpora is unknown.

If these gates are later cleared, define the entire class set from a
predeclared group-support rule, retain all difficult examples, and compare
image-only, audio-only, and paired features on the exact same observer-held-out
rows. Report macro and per-class Accuracy/NLL/Brier/ECE; the current metadata
screen does not justify selecting a class subset or starting a fit.

## Verification and scope

- `python scripts/pretrained_reuse/audit_inat_taxonomic_support.py ...` wrote
  the hash-bound external summary.
- `python -m ruff check scripts/pretrained_reuse/audit_inat_taxonomic_support.py tests/test_audit_inat_taxonomic_support.py` passed.
- `python -m pytest -q tests/test_audit_inat_taxonomic_support.py`: 2 passed.
- The source media and existing eight-taxon iNaturalist artifacts were not
  changed. No training, evaluation, or new media acquisition occurred.

## Follow-up historical media-ID overlap audit (2026-12-05)

The screen's reported zero-file scan was not evidence of zero exposure. The
first read-only audit compared the frozen candidate to nine prior train and
validation media manifests. Expanding the audit to include every local iNat
`feature-rows.jsonl`, `media-receipts.jsonl`, `train-rows.jsonl`, and
`validation-rows.jsonl` increased the inventory to 18 files and 13,575
artifact rows. After deduplicating across those artifacts, the inventory
contains 4,526 unique observation IDs and 4,526 photo IDs. The candidate
intersects the full inventory at **23 observation IDs and 16 photo IDs**.
Observation overlaps are 18 candidate train rows and five validation rows;
photo overlaps are 12 and four. The prior media-manifest-only pass accounted
for 21/15 of these; historical feature rows reveal additional reuse. No prior
audio ID inventory was present, so zero measured sound overlap must not be read
as evidence of no audio reuse.

The audit implementation and two regression tests are in
[`audit_inat_media_manifest_overlap.py`](../../scripts/pretrained_reuse/audit_inat_media_manifest_overlap.py)
and [`test_audit_inat_media_manifest_overlap.py`](../../tests/test_audit_inat_media_manifest_overlap.py).
The initial media-only hash-bound result is preserved at
`C:\CodexArtifacts\inat-animalia-known-media-overlap-audit-20261205-attempt01\overlap-summary.json`.
The expanded audit result is
`C:\CodexArtifacts\inat-animalia-known-exposure-audit-20261205-attempt02\overlap-summary.json`
(SHA-256 `63d737704c041968148e220083d36b186f121700644812cbd162b89fc18b5f7c`).
That attempt covered media manifests, feature rows, media receipts, and cached
split rows. A final broader local pass also included prior iNaturalist
`train.jsonl`, `validation.jsonl`, and `candidate-manifest.jsonl` screens while
excluding the target candidate directory itself. It found 61 identity-bearing
files (43,787 artifact rows including repeated representations), 16,324 unique
observation/photo IDs and 1,357 sound IDs. Against the candidate, the local
union overlaps at 1,367 observation IDs, 1,352 photo IDs, and 1,303 sound IDs.
This includes records that were merely seen in metadata screens; it is not a
claim that all of them trained or evaluated a model. The direct corpus and
feature overlap remains the smaller 23 observation / 16 photo IDs above.
The final summary is
`C:\CodexArtifacts\inat-animalia-full-local-exposure-audit-20261205-attempt03\overlap-summary.json`
(SHA-256 `76de2e75ec0909d13c7e893315e2568e56066248a3b4493bf4e3ca0aff5e377a`).
This remains a local inventory, not proof of global non-exposure or exhaustive
feature-use coverage. The candidate and all legacy artifacts were left
unchanged. Do not use the candidate for quality selection; direct-overlap
records require exclusion before any future training use.

## Local-identity exclusion remainder (metadata only)

To estimate whether the candidate is salvageable for a future training fit,
[`audit_inat_candidate_exposure_remainder.py`](../../scripts/pretrained_reuse/audit_inat_candidate_exposure_remainder.py)
replayed the identity exclusion against attempt-03's hash-verified 61-file
inventory. It removes a candidate row if its observation, photo, or sound ID
appears anywhere in that local inventory. The original frozen manifests were
not rewritten. This conservatively excludes 1,107 of 2,694 train rows and 261
of 916 validation rows. The remaining metadata is 1,587 train rows / 218
observers and 655 validation rows / 53 observers, with no observer or media-ID
cross-split overlap.

Four broad classes still have at least 10 independent observer groups in each
split after local-ID exclusion: Aves 99/28, Mammalia 62/21, Insecta 65/20, and
Amphibia 69/17 (train/validation). Only three have at least 20 validation
observers, and Aves still dominate the remaining rows (1,192 train and 523
validation). These counts show that an identity-filtered development subset
may remain; they do **not** clear the human paired photo/audio label review,
content-hash overlap, global exposure, source-license, or modality-necessity
gates. The candidate is still not admitted for fitting or quality selection.

The result is at
`C:\CodexArtifacts\inat-animalia-exposure-filter-support-20261205-attempt04\remaining-support.json`
(SHA-256 `a3645fe65a5e5ef4418a2dabb92156629d163572fc14ac73dcaedb1fcd2f8dcc`);
its compact receipt is
[`inat-animalia-exposure-filter-support-20261205-attempt04.json`](../../manifests/pretrained_reuse/inat-animalia-exposure-filter-support-20261205-attempt04.json).
Full local validation after adding the exclusion replay and tests: Ruff passed;
pytest **3,317 passed, 11 skipped**. No model was fit and no media was opened.

## Train-only blind paired-media review preparation (2026-12-05)

Because a shared image/audio label is only metadata evidence until humans check
that each input supports it, a small independent review packet was prepared
before any feature fit. A deterministic seed-17 selector used only the
identity-filtered **train** remainder, excluded rows whose observation, photo,
or sound ID appeared in the local historical inventory, selected at most one
record per observer, and capped each represented class at five. It produced
27 pairs: Amphibia 5, Aves 5, Insecta 5, Mammalia 5, Reptilia 4,
Malacostraca 2, and Gastropoda 1. Validation rows and labels were not used to
select the sample; the frozen validation manifest was only hash-bound.

All 27 selected observations, photos, and sounds were checked against the
official iNaturalist API response receipts; each of the three license fields
was `CC0` for all 27 records. The downloaded image and audio assets decoded.
No exact normalized-RGB image hash or perceptual-hash match (threshold 4) was
found against the 5,925 previously inventoried image rows. This is a local
content screen, not proof of global non-exposure. The first review export
contained descriptive audio tags and was withheld. A replacement packet strips
descriptive image/audio metadata while preserving normalized RGB pixels and
encoded audio packet payloads. Its 54 files were decoded and verified, and its
blank independent reviewer sheets contain no source labels or IDs.

The sanitized 27-pair packet is available at
`C:\CodexArtifacts\inat-paired-review-train-only-20261205-attempt01\blind-review-package-sanitized-attempt02.zip`
(SHA-256 `edbfee1a783d64e87b3a92e494384495668d82fc634a3df345ce348f7fe9c402`).
The public media-manifest SHA-256 is
`a9921337121b336ea72a798a31b51049a8782e5d51805888414ade88e33e936b`.
Source IDs, labels, URLs, and the label-to-blind-ID key remain in a separate
restricted local file and are not included in the archive or Git. The compact
hash-bound receipt is
[`inat-paired-blind-review-train-sample-20261205-attempt01.json`](../../manifests/pretrained_reuse/inat-paired-blind-review-train-sample-20261205-attempt01.json).

This packet is a **data-quality review sample**, not a benchmark and not a
model-quality estimate. No model, fitting, calibration, or validation scoring
was performed. iNaturalist remains
`NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION` until two independent reviewers
complete the blind sheets, agreement and uncertainty are assessed, and the
paired assets are judged to provide defensible label evidence. The small and
uneven class sample cannot support a 95–98% quality claim.

The selection, metadata sanitizer, and package validator are reproducible CPU
tools in [`select_inat_paired_asset_review_sample.py`](../../scripts/pretrained_reuse/select_inat_paired_asset_review_sample.py),
[`sanitize_inat_blind_pair_review_package.py`](../../scripts/pretrained_reuse/sanitize_inat_blind_pair_review_package.py),
[`validate_inat_blind_pair_review_package.py`](../../scripts/pretrained_reuse/validate_inat_blind_pair_review_package.py),
and [`score_inat_blind_pair_review.py`](../../scripts/pretrained_reuse/score_inat_blind_pair_review.py).
Audio remuxing and full audio decode require the optional local `av` (PyAV)
package; metadata/hash and image checks do not. Codec integration tests run when
PyAV is present and skip otherwise.
The scorer validates both completed sheets before it opens the restricted key,
binds that key to the exact sanitized-media manifest, and reports descriptive
human label-match rates and Cohen's kappa separately for image guesses, audio
guesses, and pair plausibility. Its output is explicitly not model evaluation;
tests cover incomplete-sheet fail-closed behavior, duplicate reviewer paths,
and key/manifest mismatch. After both people finish separate sheets, run it with
the review package, each response CSV, and the restricted key path; keep its
summary outside the package and Git. The targeted tests pass (15 tests); full repository verification passes Ruff,
**3,328 tests with 11 skipped**, and all CI model/dataset-catalog manifest
validation commands. Package revalidation reports 27 blinded pairs, 54
decodable assets, and the same public media-manifest hash recorded above.

Machine-readable repository receipt:
[inat-animalia-taxonomy-support-20261205.json](../../manifests/pretrained_reuse/inat-animalia-taxonomy-support-20261205.json).

## Offline staged review pages (2026-12-05)

To make the unresolved label-quality check practical without revealing labels,
an offline renderer now creates separate pages for the two blinded reviewers.
Each page shows **all photos first**, locks those guesses before revealing
audio, then shows paired photo/audio only for the correspondence judgment. It
exports the existing scorer's CSV schema and makes no external requests. Each
reviewer should use a separate browser profile or device and must not compare
responses before both sheets are finalized. Browser-local autosave is scoped
to the reviewer number and public-manifest hash; the scorer remains the
integrity gate for completed files.

The original archive was not modified. Its SHA-256 still matches
`edbfee1a783d64e87b3a92e494384495668d82fc634a3df345ce348f7fe9c402`. The
rendered pages and extracted copy are outside Git at
`D:\CodexArtifacts\inat-paired-review-rendered-20261205-attempt03\blind-review-package-sanitized-attempt02\reviewer-1.html`
and `reviewer-2.html`. The first rendered attempt is retained but superseded
because its reset action did not clear prior in-browser answers; it was not
distributed for review. Attempt 02 was also superseded after hardening reset
when browser storage is unavailable. The latest pages handle both cases.
Page hashes, public-manifest hash, source archive hash, and the non-admission
status are recorded in
[`inat-paired-blind-review-renderer-20261205.json`](../../manifests/pretrained_reuse/inat-paired-blind-review-renderer-20261205.json).
The sanitized package validator passed after extraction, including byte hashes
and full decode of all 27 audio assets and 27 images. Both generated inline
JavaScript blocks passed `node --check`. The renderer validates the package
before writing and refuses to overwrite either page. Three new CPU tests
passed; Ruff and `git diff --check` passed. This only lowers review friction:
no reviewer judgments have been
submitted, the packet is still not admitted for training or quality selection,
and no model was trained or evaluated.

Reproduce the pages from the already extracted public packet:

```powershell
python scripts/pretrained_reuse/render_inat_blind_pair_review_html.py `
  --package-dir D:\CodexArtifacts\inat-paired-review-rendered-20261205-attempt03\blind-review-package-sanitized-attempt02 `
  --output D:\CodexArtifacts\inat-paired-review-rendered-20261205-attempt03\render-receipt.json
```
