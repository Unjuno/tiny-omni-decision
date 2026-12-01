# Open Images V7 license and label-join recheck

Date: 2026-12-01 (Asia/Tokyo)

## Decision

Do not admit Open Images V7 to product-directed fitting under the repository's
current source-license allowlist. The exact train metadata snapshot contains
1,743,042 rows and every row declares CC BY 2.0; the current source gate admits
CC0-1.0, CC-BY-4.0, MIT, Apache-2.0, and BSD-3-Clause, so this snapshot has zero
policy-eligible rows. This is a policy and per-asset-rights gate, not evidence
that Open Images has no labels. Reconsider only after an explicit license-policy
decision and per-image rights review.

This result is consistent with the separate same-image choice audit: only 124
train images and 34 internal-development images supported at least one
four-choice item under its task construction. That coverage is too small for a
useful fit even if rights were resolved. See the
[multiple-choice coverage audit](R2_OPEN_IMAGES_MULTIPLE_CHOICE_COVERAGE_20261201.md)
and [selected-class audit](R2_OPEN_IMAGES_SELECTED_CLASS_DATA_AUDIT_20261201.md).

## Protocol and results

Metadata-only audit, seed 17. Official validation metadata was read only to
count author overlap; no validation labels, publisher test data, image pixels,
or sealed-audit data were accessed. The human-label CSV was filtered to
explicit `verification` / `crowdsource-verification` binary labels. Labels
without a joined train image were not treated as training examples.

| Measure | Result |
|---|---:|
| Train metadata rows / unique authors | 1,743,042 / 77,023 |
| Declared train licenses | CC BY 2.0: 1,743,042 |
| Rows allowed by current repository source-license gate | 0 |
| Official validation metadata rows / unique authors | 41,620 / 17,527 |
| Authors shared by publisher train and validation metadata | 16,232 |
| Explicit human binary label rows in V7 train label file | 58,783,034 |
| Those label rows joined to train boxable metadata | 21,485,020 |
| Conflicting image/class vote groups | 0 |
| Nonempty train `OriginalMD5` / repeated hash groups | 1,743,042 / 0 |
| Policy-eligible classes after rights filtering | 0 |

The publisher validation cohort is not author-disjoint from publisher train
metadata. The prior selected-class analysis excluded those overlapping authors
and found zero exact image/hash overlap, but it did not verify individual image
rights. Publisher-provided `OriginalMD5` is only a byte-identity check; no pixel
or perceptual duplicate check was performed here.

## Reproducibility

- Source code commit: `383afe7a689eb2a29f90421e72378c0507bb3b77` plus the
  uncommitted script/tests in this follow-up.
- Script: `scripts/pretrained_reuse/audit_open_images_train_metadata.py`
- Seed: 17
- Output: `D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-v7-metadata-audit-20261201-attempt-03\audit.json`
- Output SHA-256: `E1EB4EA269AE46DE82961CB7BC8A651205A581704B9932D09C5A3A99868275F8`
- Run: CPU-only, approximately six minutes; no GPU, model, media, or cloud compute.
- Targeted tests: 2 passed; Ruff passed for the script and tests.
- Full artifact hashes and command inputs are in
  [`open-images-license-label-join-recheck-20261201.json`](../../manifests/pretrained_reuse/open-images-license-label-join-recheck-20261201.json).

The existing local C: volume had zero free bytes during this work. All new
outputs and SQLite scratch for the completed run were placed on D:. No existing
data or checkpoint was removed or modified. A prior empty/failed SQLite scratch
attempt and a pre-existing C: temporary database were left untouched.
