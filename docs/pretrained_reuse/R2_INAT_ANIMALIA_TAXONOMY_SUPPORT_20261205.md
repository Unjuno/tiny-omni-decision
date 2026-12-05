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

1. **Historical exposure:** the expanded follow-up audit found **23
   overlapping observation IDs and 16 overlapping photo IDs** among the
   candidate's 3,610 records. It indexed 4,526 known observation/photo IDs
   from 18 prior media, feature-row, receipt, and split-row manifests; older
   artifacts contain no sound IDs, so audio exposure remains unknown. This
   confirms that the candidate is not untouched. The original Dec 4 metadata
   screen reported scanning zero JSONL files; its recorded 5,291 post-filter
   rows therefore cannot be treated as a historical non-exposure guarantee.
   Do not fit or select a model from this candidate. A future candidate needs
   to be generated against a complete, hash-bound historical identity index.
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
The expanded audit covers known local identity manifests, not every possible
historical use or global exposure. The candidate, legacy artifacts, and source
summary were left unchanged; this candidate stays not admitted for fitting or
quality selection.

Machine-readable repository receipt:
[inat-animalia-taxonomy-support-20261205.json](../../manifests/pretrained_reuse/inat-animalia-taxonomy-support-20261205.json).
