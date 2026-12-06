# Snapshot Serengeti 4x fit-cohort expert-label overlap

## Result and scope

A CPU-only, fit-only metadata join compared the 7,931 events in the frozen 4x
training cohort with the already-pinned `gold_standard_data.csv` and
`consensus_data.csv`. It found 76 fit events with expert records. Of the 76,
two were marked impossible, and 70 of the remaining 74 had exact species-set
agreement (94.6%; descriptive Wilson 95% interval 86.9–97.9%). For 78 shared
species/event count pairs, 62 count bins agreed exactly (79.5%).

These are overlap diagnostics, **not estimates of dataset-wide label quality,
model accuracy, or generalization**. The cohort was selected for balanced
training questions rather than sampled for an expert audit. Multiple count
pairs can come from the same event, and no image adjudication was performed.
The expert records are public/exposed development labels, not a blind test.
No validation IDs, publisher validation labels, predictions, media, or sealed
audit were read.

The 16 count-bin mismatches are mostly adjacent-bin differences, but include
some larger disagreements: `7 -> 10` (1), `7 -> 9` (1), and `11-50 -> 51+`
(1). Other mismatches are `1 -> 2` (1), `10 -> 11-50` (1), `2 -> 1` (1),
`2 -> 3` (1), `3 -> 4` (2), `5 -> 6` (1), `5 -> 7` (1), `7 -> 6` (3),
`9 -> 10` (1), and `9 -> 8` (1), with consensus bin listed first. This
points to image-level review of the exact disagreements before changing the
training target or sampling policy.

The earlier 2,030-event pilot overlap had 18 expert events (17 comparable),
with 15/17 species-set matches and 12/16 count-bin matches. The larger
cohort's higher observed agreement does not establish that the cohort is
better labeled: the overlap composition differs, the audit was not sampled to
estimate quality, and the old and expanded cohorts have not been tested as
independent samples. Keep the original audit unchanged.

## Reproducibility

- Cohort SHA-256: `6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724`.
- `consensus_data.csv` SHA-256:
  `1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180`.
- `gold_standard_data.csv` SHA-256:
  `87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501`.
- Audit output SHA-256:
  `501fa9ce4c630be7d23e7cce9a0a923cf0f6dcb8cbbdcff277a922a702a952e9`.
- The output is outside Git at
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-expert-overlap-scale4x-attempt-01\results.json`.
- The script accepts an alternate cohort only when its expected SHA-256 and a
  distinct audit ID are explicitly supplied. The original 2,030-event
  baseline cohort hash remains the CLI default.

No media was opened; the operation filtered both CSVs to the frozen fit event
IDs before comparison. Publisher validation and sealed-audit records were
excluded. The diagnostic does not authorize training on the expert table.

## Data-first next step

Use the exact mismatching fit event/species pairs as a review queue if the
corresponding media is available under the existing terms. Keep reviewer
judgments separate from both source labels, record visibility/ambiguity, and
do not silently relabel examples. Review count bins 5–10 and high-count
transitions alongside species-set mismatches. Only after this targeted review
should a new, separately frozen sampling policy be considered. This is
specific to the Snapshot Serengeti image-count task and does not validate the
proposed speech, video, action, or closed-loop branches.

## Artifacts

- [Machine-readable receipt](../../manifests/pretrained_reuse/snapshot-serengeti-scale4x-fit-expert-overlap-20261206.json)
- [Scale-up training result](R2_SNAPSHOT_SERENGETI_SCALE4X_DATA_TRAINING_20261206.md)
- [Original pilot fit-label overlap](R2_SNAPSHOT_SERENGETI_CROSS_ATTENTION_PATHA_20261206.md)
