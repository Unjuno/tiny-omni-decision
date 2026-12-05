# BSD35k-CS exact-duplicate review addendum — 2026-12-03

## Why this addendum exists

The frozen 457-ID audit sample yields 453 reviewable audio files after four
validated duration exclusions. A read-only overlap check against a later
in-progress full-corpus manifest found that the frozen sample contains none of
the four exact duplicate-hash groups in that manifest. Two duplicate groups
have conflicting source classes, and one cross-class duplicate crosses the
deterministic uploader folds. The original sample stays frozen and unchanged.

To make those conflicts reviewable, a separate eight-row blinded addendum was
created from the current acquisition prefix. It contains both records from all
four exact duplicate groups. Two reviewers receive independently ordered
sheets; source IDs, classes, uploader names, and per-file hashes are held in a
separate restricted key. The duplicate-group relationship itself is not
included in reviewer-facing files.

## Frozen input and package

- Full acquisition attempt-07 was `IN_PROGRESS` at capture; the package is
  valid only for this immutable manifest snapshot, SHA-256
  `c9ac94046e0da7fe70fdc88d5481e2b51d4e35127f7f13f507ff9338b3f33c5e`.
- The snapshot had four exact duplicate groups (eight rows, four excess rows),
  two cross-class groups, one cross-fold group, and zero overlap with the
  frozen review sample.
- Reviewer package:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-duplicate-review-package-20261203-attempt-01`
- Public package-manifest SHA-256:
  `0fdfe1f89d54f7ce337b9bc97abe9671e8a418e116e7bd173b6e37d7e0252902`.
- Restricted key:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-duplicate-review-restricted-20261203-attempt-01\restricted-key.json`
- Restricted-key SHA-256:
  `6de9f6a7467d04cf71e880ccb2e03f19404547ad611ca775cdcdb06575cf8050`.
- The public package contains eight audio clips, two blank reviewer sheets,
  taxonomy descriptions, and independent-review instructions. The restricted
  key contains the source mapping and attribution.

The package is `BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED`. It supplements the
existing frozen sample and does not replace any of its 457 records. The
full-corpus acquisition continues independently. Additional exact duplicates
may appear before it completes, so this addendum cannot stand in for the final
full-corpus duplicate audit.

## Handling and decision

This operation read the current acquisition manifest and copied only the
eight hash-verified, allowlisted audio records into a new D: output directory.
The live acquisition, frozen sample, reviewer package, and existing run
artifacts were not modified. No model, GPU, sealed evaluation, or model-fit
data was used. No duplicate was removed or relabeled.

BSD35k-CS remains `NOT_ADMITTED_FOR_FIT`. Independent review and adjudication
are still pending. After acquisition completes, rerun the media hash closure
over the complete frozen corpus, group duplicate media identities into the
same split without discarding records, and prepare any additional blind label
audit needed for newly found conflicts.
