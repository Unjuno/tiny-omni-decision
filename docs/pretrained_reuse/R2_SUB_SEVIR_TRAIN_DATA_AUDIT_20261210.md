# Sub-SEVIR TRAIN data receipt and quality audit — 2026-12-10

## Decision

`DATA_RECEIVED_SPLIT_FROZEN_TRAIN_SMOKE_ONLY`; this is a data-quality and
provenance milestone, not model admission or a quality result. The only pixel
and label values inspected were 192 selected rows from the TRAIN partition.
No model was fitted, no validation or sealed-audit feature/label values were
returned, and no GPU was used. Do not treat the heuristic groups below as
verified independent storms.

## Source and byte-level provenance

- Source: sub-SEVIR v0.1, [Zenodo record 7011372](https://zenodo.org/records/7011372),
  licensed CC BY 4.0. The intended data-derived model task must still be
  attributed under the applicable terms.
- The downloaded outer archive is 1,974,264,123 bytes; publisher MD5 is
  `94ae916d24224500c2f531bb61440dab`; SHA-256 is
  `3c8f89da9f28485dfa0b47f6f3394abe92cbf9be02f5c7bb6ca2deb2d6d05856`.
- The nested TRAIN archive is 1,432,778,924 bytes; SHA-256 is
  `490c61a0afb3f38e63209d1cbdb89152d53d8fcd314abdf05622cff1c1c487f9`.
  It is byte-identical to the corresponding member of the outer archive.
- All 1,434 extracted TRAIN Zarr files (1,548,169,173 bytes) were compared
  against the nested archive member and matched byte-for-byte; no extra local
  files were found.
- The pinned MIT catalog is from
  `MIT-AI-Accelerator/eie-sevir@eb061805d61daba07572da4753a165b0ad64d5c3`.
  `CATALOG.csv` is 33,838,047 bytes, SHA-256
  `3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57`.
- Source description: four predictor channels (`ir069`, `ir107`, `vil`,
  `vis`) sampled in 12 consecutive five-minute frames (48×48); binary
  lightning-present labels are derived from the spatial class mask. This is a
  narrow synchronized image/sensor temporal task, not a general multimodal
  decision benchmark.

The outer archive contains TRAIN and validation archives but no test archive,
despite the source README describing a test archive. The validation member was
not extracted or inspected in this audit. The expected publisher test payload
is therefore missing from the received archive; do not substitute validation
or sealed-audit data for it.

## Group split frozen from metadata

The split tool reads TRAIN IDs/timestamps and the pinned catalog only. It
connects records sharing a NOAA episode and records with overlapping
spatiotemporal windows (four-hour maximum temporal gap, zero spatial bbox gap),
then deterministically assigns whole connected components with seed 17. This
is a conservative leakage-control heuristic, not verified meteorological
storm identity. It yields 2,399 candidate groups (size min/median/max 1/1/40):

| Partition | Frame samples | Event IDs | Candidate groups |
| --- | ---: | ---: | ---: |
| Train | 42,108 | 3,509 | 1,678 |
| Validation | 8,520 | 710 | 359 |
| Sealed audit | 9,372 | 781 | 362 |

The membership is frozen outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2\subsevir-group-split-20261210-attempt-01`.
Hashes:

- `development-membership.json`: `b8105cc10bc4b776a733647c4d6df5aa07c479a9a1f75172a44b995653c9d266`
- `sealed-audit-membership.json`: `81674a7c0833189d89c4f313c25cbda5b52b9fadb32b67e93f7d17d92a2ac2d2`
- `split-report.json`: `03316d520b948b7a4e32c1f2e84cc2353d665f42fdd781a79fd3c77ef458e9f0`
- TRAIN Zarr metadata: `cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a`

Metadata audit found 51 events with duplicate sample-time coordinates and 60
events with a non-five-minute step in source order. Investigate these before
temporal-window construction; do not silently interpolate or discard them.

## TRAIN-only data quality smoke

A deterministic 16-event TRAIN-only sample returned 192 frame rows, with
features shaped `(192,48,48,4)` and spatial labels `(192,48,48)`. All sampled
feature values were finite; spatial labels were binary. Derived frame targets
were 84 lightning-present and 108 no-lightning, with 1.12% positive pixels.
This tiny sample checks decodability and basic value integrity only; it does
not establish label correctness, source representativeness, or task quality.
The receipt hash is
`b5cc338e25ffc7bfd6d47771493968c08bccbbf45b9df8f31e4da2b2f1d0b356`.

The Zarr feature array uses shared chunks of 7,500 rows. Reading a TRAIN row
may decompress bytes in the same physical chunk as rows assigned to other
partitions. The smoke returned only selected TRAIN rows and never requested
validation/audit labels, but this storage layout prevents a strict claim that
their underlying compressed bytes were untouched. Before routine training,
materialize explicit split-specific caches, hash them, and make every reader
accept a partition-specific input only. Never expose the sealed-audit cache to
iterative training or checkpoint selection.

## Gate and next data work

Before fitting a Path A model:

1. independently review the group-connectivity rule and diagnose the timestamp
   anomalies without consulting sealed-audit content;
2. create and hash split-specific caches from the frozen membership, with an
   automated cross-partition event/group exclusion check;
3. validate target construction against the source label definition and
   preregister the narrow task and its baseline;
4. inspect the validation archive only as development validation after cache
   isolation is implemented; preserve the missing test-archive limitation;
5. run an annotation/label-quality audit on TRAIN only before treating the
   derived target as trustworthy.

No training or evaluation has started from this corpus. This result provides
evidence that the data are readable and traceable, while leaving the central
label and independence questions open.
