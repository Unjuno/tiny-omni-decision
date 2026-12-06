# Snapshot Serengeti train species mismatch profile — 2026-12-06

## Result

The pinned train-only recheck reproduces the existing LILA/Dryad crosswalk
result: **227,538 exact species-set matches and 1,430 mismatches** among
228,968 non-human consensus events represented by a LILA subject. The
remaining 1,834 of 230,802 non-human train consensus events have no LILA
subject in the metadata. This profiling does not change the existing
`NOT_ADMITTED_FOR_FIT` decision.

The 1,430 mismatches are not a single systematic spelling issue. After the
existing `_canonical_species` normalization (case-fold and remove
non-alphanumeric characters, with no new aliases), 765 events differ by one
species label and 665 differ by two labels. The most frequent one-sided gaps
are missing `wildebeest` (143 events), missing `otherbird` (118), extra `zebra`
(91), and extra `wildebeest` (73). Common substitutions include
`impala`/`gazellegrants` (64), `gazellegrants`/`gazellethomsons` (56), and
`gazellethomsons`/`gazellegrants` (37). These are observed cross-file
disagreements, not adjudicated truth or proof of a particular cause.

The mismatch counts occur across 169 of 179 train sites. The most affected
site has 35; the ten sites with the highest counts account for 276/1,430
(19.3%). This does not establish that errors are spatially random, but it does
not point to one site as the dominant source either. Seven mismatches have an
extra LILA `human` label despite the source consensus event having no human
label; preserve the existing whole-event privacy exclusion policy.

## Method and reconciliation

The audit uses the six hash-pinned LILA v2.0 season metadata archives, the
pinned Dryad consensus CSV and publisher site split. It parses all archive
annotations to identify sites, but only aggregates annotations belonging to
publisher train sites. Validation labels are not aggregated, and no sealed
audit, media, model, or GPU is used. Empty-only train subjects are retained as
empty observed species sets so the result matches the established per-season
crosswalk semantics.

An initial implementation omitted empty-only subjects and consequently
reported 1,004 rather than 1,430 mismatches. Comparing against the existing
hash-pinned audit isolated 426 empty-only subjects that had been treated as
missing; the implementation was corrected and the full train-only pass then
matched the established counts exactly. Regression tests cover empty-only
subjects, genuine species gaps, case-only normalization, human exclusion, and
missing source crosswalks.

The detailed reproducibility receipt, including source hashes, class gap
frequencies, top signatures, site distribution, and output hash, is
[`snapshot-serengeti-train-mismatch-profile-20261206.json`](../../manifests/pretrained_reuse/snapshot-serengeti-train-mismatch-profile-20261206.json).
The full machine output is preserved outside Git at
`D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\train-mismatch-profile-20261206.json`.

## Data decision

This supports a concrete data-quality constraint: do not silently train on
the union of the two label sources or claim the disagreement is harmless.
Before fitting, define a train-only policy for mismatched and unmatched
events, inspect support after that policy, and lock the exact sample IDs and
grouping by capture event. The public validation and sealed audit must remain
outside policy tuning. No labels were corrected, examples were deleted, or
aliases added in this profiling step.
