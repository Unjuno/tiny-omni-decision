# sub-SEVIR CF timestamp provenance recheck — 2026-12-11

## Finding

The publisher Zarr `n_samples` coordinate declares absolute CF time in minutes
since a split-specific origin. We compared those values to each event's
`time_utc` and `minute_offsets` in the pinned original SEVIR catalog
(`eb061805d61daba07572da4753a165b0ad64d5c3`). The declared timestamps mostly
fall outside the corresponding event's available source window:

| Partition | Rows | Events | Rows matching catalog `minute_offsets` | Rows matching pinned reader frame offsets | Events fully matching catalog offsets / reader offsets | Exact monotonic 5-minute coordinate steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Publisher TRAIN | 60,000 | 5,000 | 2,563 (4.27%) | 2,780 (4.63%) | 173 / 185 | 4,940 |
| Publisher validation | 11,527 | 1,000 | 499 (4.33%) | 477 (4.14%) | 31 / 30 | 987 of 991 events with at least two rows |

The catalog-offset median nearest error was 631.67 minutes in TRAIN and 604.58
minutes in validation. Duplicate coordinate events remain 51 and 4 respectively.
For example, TRAIN event `R18082521517266` has catalog center
`2018-08-25 21:51:15`, while its first declared sample time is
`2018-08-25 00:15:00`; its 12 coordinates then advance in five-minute steps.
The validation event `R19062505507910` similarly starts at
`2019-06-25 00:25:00`, over five hours before its catalog center.

This is a confirmed inconsistency between the declared absolute Zarr time
coordinate and both the pinned catalog windows and the upstream reader's
canonical frame offsets. The upstream reader at revision
`eb061805d61daba07572da4753a165b0ad64d5c3` defines frame times from -120 to
+120 minutes in 5-minute steps and assigns a single frame's timestamp by
adding the selected frame offset to catalog `time_utc`. The official dataset
description says sub-SEVIR retains 12 steps (one hour) from each event; the
tutorial notebook describes each scene as 12 time steps. None exposes the
sub-SEVIR transform that explains the observed shift. We therefore do not
rewrite the coordinate or infer a corrected time.

## Scope and impact

The audit loaded only the `id` and `n_samples` coordinates and the original
catalog. It did not read feature or label arrays, use the sealed audit, modify
the source corpus, or change the saved model and predictions. The arrays share
the same Zarr row dimension, but this audit does not independently establish
that each feature image and label mask is the correct source-time pair.

The previously reported DINOv2 readout numbers remain an observed result on
the supplied publisher Zarr rows. Interpret them as **per-row classification
of the publisher lightning-label target**, not as a verified same-time
meteorological detection result. The data support no absolute-time, temporal
forecasting, or world-model claim until the publisher's timestamp transform
and row-to-source alignment are explained. Event IDs remain available for the
existing event/source grouping rule, but this coordinate mismatch raises a
data-provenance concern that must be resolved before any sequence task.

## Reproduction

The coordinate-only audit is implemented in
`scripts/pretrained_reuse/audit_subsevir_catalog_time_alignment.py`; unit tests
cover coordinate parsing, expected-window matching, and the distinction
between relative row order and catalog alignment.

It used the same frozen source files as the existing R2 result:

- TRAIN Zarr and validation Zarr listed in the result manifest.
- Catalog revision `eb061805d61daba07572da4753a165b0ad64d5c3`, SHA-256
  `3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57`.
- CF offset match tolerance: 60 seconds, accounting for catalog center times
  that include seconds while offsets are integer minutes.
- External receipts: `C:\CodexArtifacts\pretrained-reuse-r2-local\subsevir-time-alignment-20261211-attempt-04\train-time-alignment.json` and `validation-time-alignment.json`.
- TRAIN receipt SHA-256: `42e161f59895ba7a28f32e781ee40ea446d4f896fdc9d7933104ad87d3f9aee4`.
- Validation receipt SHA-256: `edcd82de7432fdaba8039e65a08166752637ca6cef5bee7f7c631abbe35e8a0b`.

The official sub-SEVIR page identifies the data as 5-minute, 48×48 input for
lightning classification and links the tutorial repository. The official
reader's frame offset and timestamp behavior is pinned in
[`eie-sevir/generator.py`](https://github.com/MIT-AI-Accelerator/eie-sevir/blob/eb061805d61daba07572da4753a165b0ad64d5c3/sevir/generator.py).
The tutorial notebook is pinned at commit
[`e903c7c3c22d8bc8c0a6058394bee21ae7eddca7`](https://github.com/ai2es/WAF_ML_Tutorial_Part2/tree/e903c7c3c22d8bc8c0a6058394bee21ae7eddca7/jupyter_notebooks).
The paper's description of the 12-step sampling is available in the
[NOAA repository copy](https://repository.library.noaa.gov/view/noaa/52813/noaa_52813_DS1.pdf#page=11).

## Decision

Do not use `n_samples` as absolute time and do not create future/past targets
from it. Keep the frozen R2 result as a limited row-level baseline with this
qualification. Before any temporal/multimodal sequence experiment, obtain and
pin the publisher's transform or independently reconstruct row-to-source
timestamps from the original source records and verify feature/label alignment
for a predeclared sample. If that evidence cannot be obtained, choose a dataset
with auditable source timestamps rather than repairing these values by guess.
