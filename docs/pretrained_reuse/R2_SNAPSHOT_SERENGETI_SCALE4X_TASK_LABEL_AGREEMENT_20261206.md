# Snapshot Serengeti 4x fit task-label agreement

## Finding

The earlier expert-overlap audit compared complete species sets and shared
species counts for the selected events. This addendum instead matches the
actual `presence` and `count` queries used in the frozen 4x fit cohort to the
same expert table, at the same event/species/task grain.

Among comparable fit questions, source-expert labels matched the cohort target
for 71/74 presence queries and 25/27 count queries. The compared presence rows
cover 74 fit events across 48 sites; the count rows cover 27 fit events across
21 sites. Two event queries were excluded because the expert table marks those
events impossible; three count queries lacked a species label shared by both
sources. These are small, selected source-overlap subsets, **not population
error rates or model accuracy**. Per-species denominators are only 1–13, and
some event-level labels may be correlated.

The five task-level disagreements are:

- Presence: one `gazellegrants` and two `impala` fit targets say “yes” while
  the expert table has no corresponding species entry.
- Count: one `buffalo` fit target is `10` while the expert bin is `11-50`; one
  `wildebeest` target is `1` while the expert bin is `2`.

No images were opened to resolve these differences. Their query IDs are kept
only in the hash-bound external audit output, not duplicated in this Git
receipt. The broader 70/74 species-set and 62/78 all-species count comparisons
remain valid at their different grain; the task-specific results answer a
narrower question about the actual eight-species fit targets.

## Task-specific agreement by species

| Task / species | Compared queries / unique events | Exact agreement |
|---|---:|---:|
| Presence / buffalo | 11 / 11 | 11/11 |
| Presence / elephant | 8 / 8 | 8/8 |
| Presence / gazellegrants | 10 / 10 | 9/10 |
| Presence / gazellethomsons | 8 / 8 | 8/8 |
| Presence / giraffe | 4 / 4 | 4/4 |
| Presence / impala | 10 / 10 | 8/10 |
| Presence / wildebeest | 13 / 13 | 13/13 |
| Presence / zebra | 10 / 10 | 10/10 |
| Count / buffalo | 7 / 7 | 6/7 |
| Count / elephant | 2 / 2 | 2/2 |
| Count / gazellegrants | 1 / 1 | 1/1 |
| Count / gazellethomsons | 1 / 1 | 1/1 |
| Count / giraffe | 2 / 2 | 2/2 |
| Count / impala | 3 / 3 | 3/3 |
| Count / wildebeest | 8 / 8 | 7/8 |
| Count / zebra | 3 / 3 | 3/3 |

The denominator is the number of directly comparable source-expert queries;
it excludes the stated impossible/missing-species cases. The by-species rows
are descriptive only; small cells make their exact fractions unstable.

## Integrity and limitations

- Cohort, consensus, and expert CSV hashes were verified before reading.
- Only event IDs present in the frozen fit query list were retained for label
  comparison. Validation labels, publisher-validation rows, predictions,
  image files, and sealed-audit data were not used.
- The script verifies that each saved fit target agrees with the corresponding
  consensus source value before comparing it with the expert record.
- Repeated query IDs and event-to-site inconsistencies fail closed.
- Missing expert records, impossible events, and count species absent from
  either source are excluded and counted explicitly.
- Source expert records are exposed development labels. Their disagreement
  does not by itself prove which source is correct; resolving it needs a
  blinded image review with fit IDs only.

This audit does not alter labels, retrain a model, or justify a new sampling
policy. If a later blinded review is prepared, mix disagreements with
same-species/task agreement controls, keep source values in a separate key,
and describe it as targeted adjudication rather than a representative quality
sample.

## Reproduction and artifacts

The extension preserves the prior pilot cohort hash as the CLI default. A
different cohort requires both its explicit expected SHA-256 and a distinct
audit ID. Regression tests cover the alternate pin and task-grain comparisons.

- Cohort SHA-256:
  `6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724`.
- Consensus SHA-256:
  `1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180`.
- Expert CSV SHA-256:
  `87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501`.
- Audit script SHA-256:
  `ff722b071522a581a3a4a42ff044db1bbbf1ab7f9746c3c80a2de0eee126dc29`.
- Output SHA-256:
  `64adec7f824f6982cf1b40b0400f66409aa70a89a7fdfd8c85c369159cf2d762`.
- Full output (includes fit query IDs for any future review; outside Git):
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-expert-overlap-scale4x-attempt-03\results.json`.
- [Compact machine-readable receipt](../../manifests/pretrained_reuse/snapshot-serengeti-scale4x-task-label-agreement-20261206.json).

No new media, GPU, paid compute, training, checkpoint, or validation access was
used.
