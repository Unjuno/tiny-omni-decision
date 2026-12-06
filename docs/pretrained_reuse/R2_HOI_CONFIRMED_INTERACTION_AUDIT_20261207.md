# Hoi! confirmed interaction-label audit — 2026-12-07

## Disposition

`NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`.

This metadata-only audit joins the publisher's current version 1 catalog with
its small `interaction_splitting_info_*_confirmed.json` annotation files. It
does not inspect or acquire video, force, tactile, RGB, point-cloud, or other
sensor payloads. It does not use model outputs or evaluation labels. The
publisher's [dataset record](https://bonndata.uni-bonn.de/dataset.xhtml?persistentId=doi%3A10.60507%2FFK2%2FQODWTV&version=1.0)
declares CC BY 4.0. Participant-use scope remains unverified in the existing
source screen, so no media use or fit is admitted by this audit.

## What the confirmed annotations contain

At retrieval, the official Dataverse API returned dataset version `1`; the
4,269,526-byte metadata response had SHA-256
`a99356070fd2215cc86870971055bf194e43ee40209d454fb8513998f61f6f6a`. The
catalog listed 100 confirmed annotation files. Six were catalogued as
zero-byte; the remaining 94 small JSON files were fetched in memory, parsed,
and hashed. Two files were alternate-name byte-identical copies of existing
files; they were recorded but not counted twice. After exact-copy deduplication
there were 92 unique logical annotation sets (24 gripper, 24 hand, 22 UMI,
22 wrist). Raw annotation files were not persisted.

Those 92 files contain 1,418 labeled windows: 711 `open` and 707 `close`.
Deduplicating the repeated modality/embodiment records by their publisher
`(scene, index)` keys yields only **187 observed candidate articulated-part
groups**. Per-mode group counts are 187 gripper, 187 hand, 170 UMI, and 169
wrist. The gripper/hand group intersection is 187; gripper/UMI is 170; and
gripper/wrist is 169. Thus the 1,418 windows are repeated observations, not
1,418 independent examples. These keys still do not prove distinct physical
objects or independent source groups. The paper separately reports seven
human demonstrators, which is the relevant ceiling for person-held-out claims.

The available gripper annotations have 187 scene/index groups, with 187 open
and 185 close windows. Three windows have no object index and cannot be assigned
to a group. Another 55 labeled windows have valid start/end timestamps but a
recorded `duration_s` of zero. Six confirmed annotation files are empty. The
source provides no inter-rater agreement measure in the inspected materials;
the filename's `confirmed` suffix alone does not establish independent label
quality. No difficult or incomplete cases were removed from the counts.

The 20 small per-scene joint JSON files (29,704 bytes combined) enumerate 190
typed articulation entries: 105 prismatic and 85 revolute. They match 179 of
the 187 observed scene/index candidate groups (94 prismatic, 85 revolute); the
other eight are `bedroom_4/14` and `livingroom_1/8` through `livingroom_1/14`.
The publisher reports 381 articulated objects/parts, which this metadata join
does not reconcile. Treat that published count, the 190 typed entries, and the
187 annotation groups as different quantities until the publisher's identity
mapping is clarified.

The 187 observed gripper groups are below the roadmap's provisional 200-group
screen. Earlier package-path metadata produced 198 sensor-bearing candidate
keys before a confirmed-label join; that is still below 200 and is not a
count of independent people. The six empty files and missing indices leave
full confirmed label coverage unresolved. The [Hoi! source screen](R2_HOI_SOURCE_SCREEN_20261102.md)
also records 38 environments, 381 reported articulated objects, a roughly
2,967 GiB release, and an estimated 43.6 GiB for the previously considered
UMI video + telemetry sweep. No small synchronized video + sensor subset has
been demonstrated.

## Task and architecture implication

`open`/`close` windows paired with video and instrumented-gripper streams
could support a narrow temporal interaction study. But this audit does not
establish that both video and force/tactile inputs are required to predict the
same target, nor does it establish object-disjoint split membership or
participant-consent scope. The dataset's distinct articulation and force
targets could motivate task-specific losses later, but first the target
contract, annotator reliability, group identity, and compact legal media subset
must be verified. Do not train separate output branches or an ensemble from
these counts alone.

The immediate next data step is to resolve source-defined part identity across
embodiments and the six empty confirmed files using publisher documentation or
metadata, then assess whether an object-held-out task can be formed without
mixing repeated embodiments. If the verified task remains below 200 independent
groups or cannot establish a useful validation set, retain Hoi! as a
low-power mechanism candidate and continue searching. Do not lower the bar
silently or reinterpret the seven-person cohort as broad human diversity.

## Reproduction and artifact

The audit is reproducible with
[`scripts/audit_hoi_confirmed_interactions.py`](../../scripts/audit_hoi_confirmed_interactions.py).
Unit tests are in
[`tests/test_hoi_confirmed_interactions.py`](../../tests/test_hoi_confirmed_interactions.py).
The script bounds each metadata fetch to 256,000 bytes, caps concurrency at
eight requests, rejects unexpected dataset versions and malformed indices,
and reports empty files and windows without identity rather than silently
counting them as valid groups.

Machine-readable output was saved outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\hoi-confirmed-interaction-audit-20261207-attempt-01\audit.json`.
Its SHA-256 is
`6DBA21043CAFB012FD44D15480023C1216E4060EACD4E935FD261CCAE1CBAED7`.
No raw annotations or media were saved. Targeted verification: nine unit tests
passed; Ruff passed. No GPU, training, feature extraction, or paid compute was
used.
