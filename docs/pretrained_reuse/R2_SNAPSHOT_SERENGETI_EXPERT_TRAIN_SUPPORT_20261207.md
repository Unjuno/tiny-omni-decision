# Snapshot Serengeti TRAIN expert-label support audit — 2026-12-07

## Result

This label-blind-to-validation audit measures how the publisher's TRAIN
consensus species sets agree with the available expert reference records, and
how that reference support is distributed by species and camera site. It did
not train or score a model. The official validation labels, official test, and
project sealed audit were not loaded. The validation site roster was used only
to verify the publisher split and report its site count.

The pinned TRAIN partition contains 179 camera sites and 238,162 consensus
capture events. Expert records map to 3,066 of those events. After excluding
21 expert `impossible` rows, 2,972 of 3,045 event-level species sets match
exactly (97.60%). For a privacy-safe modeling subset, excluding any event with
a human label in either the consensus or expert set leaves 2,984 expert-backed
events across 135 sites. This subset is a source-quality aid, not an independent
model evaluation.

| Species | Expert-positive events | TRAIN sites | Consensus precision | Consensus recall |
|---|---:|---:|---:|---:|
| wildebeest | 1,316 | 101 | 0.995 | 0.991 |
| zebra | 726 | 98 | 0.999 | 0.996 |
| buffalo | 206 | 48 | 0.990 | 0.971 |
| gazelleThomsons | 156 | 21 | 0.981 | 0.994 |
| impala | 146 | 23 | 0.986 | 0.966 |
| otherBird | 103 | 42 | 0.988 | 0.777 |
| warthog | 100 | 39 | 1.000 | 1.000 |
| giraffe | 71 | 37 | 1.000 | 1.000 |
| elephant | 67 | 38 | 1.000 | 0.985 |
| gazelleGrants | 33 | 18 | 0.853 | 0.879 |

Per-species precision/recall above compares the consensus set with expert sets
only on the 2,984 privacy-safe expert-backed TRAIN events. It is annotation
concordance, not model accuracy. Species with fewer positive examples have
wide uncertainty and should not be treated as validated classes. The expert
subset is not documented as a random sample, so high aggregate agreement does
not establish the quality of all TRAIN labels.

## What this changes for data and model work

The prior 4x Path A cohort had only 18 expert-overlap events, despite using
7,931 unique fit events. That cohort's data-volume result therefore does not
resolve class-specific target quality. This audit shows that additional expert
reference support exists for several common species, while `otherBird` and
`gazelleGrants` show notable consensus recall gaps; other species have very
small expert support.

Do not relabel, drop difficult rows, or change the fixed development cohort
based on model scores. If a future TRAIN-only study uses the expert-backed
subset, freeze its site split before fitting, retain the multi-label target,
report support per species/site, and keep source validation/test/sealed data
out of checkpoint selection. Do not add count or behavior losses based only on
their availability: the separate quality audit found weaker count agreement
and no expert behavior gold.

### Reconciliation with prior Path A exposure

This expert subset is **not a fresh independent evaluation cohort** for the
existing Path A model. The prior Snapshot internal split assigned all 179
publisher-TRAIN sites to 143 fit sites and 36 development sites, and the
scale4x experiment used both groups (7,931 fit events and 1,990 development
events). The expert audit also covers publisher TRAIN sites, so its 135
modelable sites overlap that already-exposed site universe. The earlier
fit-site expert coverage audit likewise examined the 143 fit sites. These
lineages are recorded in:

- `R2_SNAPSHOT_SERENGETI_INTERNAL_SITE_SPLIT_SUPPORT_20261206.md` at
  `9d13acb8ae61d0598c3638299041ee3fb35d65b3`.
- `R2_SNAPSHOT_SERENGETI_SCALE4X_DATA_TRAINING_20261206.md` at
  `3beeb7abdb86dc9162d9d1dd2161dc74d37f6698`.
- `R2_SNAPSHOT_SERENGETI_FIT_SITE_EXPERT_COVERAGE_20261206.md` at
  `2f1aa65e48702c000dc5153e13178316aef15c48`.

Consequently, the 97.60% figure is annotation agreement on a sparse,
non-random TRAIN reference subset; it is neither model accuracy nor evidence
that a new split from these same sites would be blind to prior development.
Do not use it to select another Path A checkpoint or claim an independent
generalization result. A new train-only study can still answer a separately
predeclared question, but its site split and intended inference must be
explicit, and comparisons to prior Path A results must be labeled as
historically exposed. For an independent quality claim, obtain new
rights-cleared source groups with adjudicated labels, or freeze a genuinely
untouched group-level source before any model or task selection; retain the
source's official validation/test and the project sealed audit as untouched.
The fixed Path A development predictions overlap only 19 modelable expert
questions across 14 sites, with no expert/consensus target disagreements;
their sparse post-hoc scores are documented separately in
[`R2_SNAPSHOT_SERENGETI_PATHA_DEV_EXPERT_OVERLAP_20261207.md`](R2_SNAPSHOT_SERENGETI_PATHA_DEV_EXPERT_OVERLAP_20261207.md)
and must not be treated as a new evaluation.

## Reproduction and provenance

- Base repository commit: `8aff7a784e65c7740c6e69f06601b777cbd88ccd`.
- Audit script SHA-256: `2dcc115ab41ba856b12f9deb5988b7e7392abf8de71a6c6e9cafe846327e4fb5`.
- Focused tests: `python -m pytest -q tests/test_audit_snapshot_serengeti_expert_train_support.py` — 3 passed.
- Ruff: `python -m ruff check scripts/pretrained_reuse/audit_snapshot_serengeti_expert_train_support.py tests/test_audit_snapshot_serengeti_expert_train_support.py` — passed.
- Result: `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\expert-train-support-20261207-attempt-01\result.json`.
- Result SHA-256: `0b5ffabf8bc073427ded36b3f2936334e71896de46b283165017e0dcd5f5be8e`.
- Tracked aggregate manifest: [`snapshot-serengeti-expert-train-support-20261207.json`](../../manifests/pretrained_reuse/snapshot-serengeti-expert-train-support-20261207.json), same SHA-256.
- Inputs and SHA-256: consensus `1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180`; expert labels `87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501`; image index `e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba`; site split `769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e`.
- CPU-only metadata processing; no media, model weights, GPU, or evaluation labels were loaded.

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_serengeti_expert_train_support `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --expert D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\gold_standard_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\expert-train-support-20261207-attempt-01\result.json
```

This remains image-only development evidence and does not close the joint
multimodal data gate or the product quality target.
