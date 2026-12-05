# Snapshot Serengeti train media sample — 2026-12-06

## Result

All **6 preselected wildlife paths** from the earlier media HEAD screen were
retrieved once and decoded as JPEGs from the official LILA Azure release.
Their exact paths join to one Dryad `CaptureEventID` each. All six sites are
publisher train sites (`B03` or `B04`), all six have a non-human species label,
and the LILA / Dryad species labels agree under the existing
`audit_snapshot_serengeti_lila_index._canonical_species` normalization.

This is a fixed path-availability sample, not a random sample of the corpus,
not a label-quality estimate, and not a model evaluation. It covers only two
camera sites, with three zebra rows and one row each for other-bird, Thomson's
gazelle, and giraffe. No validation or sealed-audit record was used. The image
payloads were read into memory and not saved.

## Per-example record

| Season | Site | CaptureEventID | LILA label | Dryad label | Bytes | Dimensions | Media SHA-256 |
|---|---|---|---|---|---:|---|---|
| S1 | B04 | `ASG0002kjs` | zebra | zebra | 635,647 | 2048×1536 | `274135175afa70b369042dd2803c9b60d1587edd4cf5364eb55e5ccd6065ba4a` |
| S2 | B04 | `ASG0003evl` | zebra | zebra | 1,530,884 | 2048×1536 | `cc6aba2ae00b1b3267c9784c938dbefa8c77603ca825564a01a98957dc4ede09` |
| S3 | B04 | `ASG0007w20` | zebra | zebra | 1,695,831 | 2048×1536 | `8e35356b1ded3bc9e87e278705712cd587c00be67e99a1be953ef0e025cddf1b` |
| S4 | B03 | `ASG000c5ti` | `otherbird` | `otherBird` | 847,442 | 2048×1536 | `9129290a0a6d4c98519dd5773c998348ab9e8da90aa24b40f0c3df7cce9df095` |
| S5 | B03 | `ASG000mz46` | `gazellethomsons` | `gazelleThomsons` | 913,037 | 2048×1536 | `d6bd282428e50aefc273feb2c9ef13e869ce1c0f416ed46edd1fa8ced24273ea` |
| S6 | B03 | `ASG000xz5q` | giraffe | giraffe | 538,667 | 2048×1536 | `cc0de4a103729789449432fca8f2997b524325bcbf583f8693d1686765ad5dd4` |

S4 and S5 differ in raw capitalization only. The existing source audit
case-folds species names and removes punctuation before comparing them; this
normalization maps those two pairs to equal values. No new alias was added and
no target was manually changed. The authoritative normalization is in
`scripts/pretrained_reuse/audit_snapshot_serengeti_lila_index.py`.

## Interpretation

The sample confirms the official media path is live and the tested objects are
readable. It does not estimate the retrieval rate for the 227,538-event
metadata-clean train candidate, verify pixels against expert labels, or clear
the source for fitting. Remaining gates include full-cohort media availability
or deterministic bounded sampling, the 1,430 train species-set discrepancies
in the audited crosswalk, long-tail group support, source-specific rights
obligations, and encoder pretraining overlap. Keep `fit_admitted` false.

The full machine-readable per-file evidence is in
[`snapshot-serengeti-train-media-sample-20261206.json`](../../manifests/pretrained_reuse/snapshot-serengeti-train-media-sample-20261206.json).
