# sub-SEVIR train label-horizon support audit — 2026-12-01

## Question and safe-run boundary

This train-only audit asks how much within-event label support exists for
predicting lightning at 5, 15, 30, and 60 minutes after the last observed
5-minute frame. The fixed persistence baseline predicts the last observed
`label_1d_class` value. The successful attempt used only the frozen train
groups and labels; it did not read feature arrays, model predictions or weights,
validation labels, or a sealed-audit partition. It used no GPU.

The source-group split is frozen at SHA-256
`2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7`; the
newline-terminated train sample-ID SHA-256 is
`128ac54eece12711bdaaf71a7cb1ba148d93a2d8f09dad7f4d990a72cd8edc0b`.
The train cohort contains 9,032 target rows, 2,265 event IDs, and 1,675 frozen
source groups.

## Horizon support and persistence baseline

| Horizon from last observed frame | Same-event train targets | Events | Source groups | Persistence Accuracy | Change rate, macro-group (95% CI) |
|---|---:|---:|---:|---:|---:|
| 5 min | 9,032 | 2,265 | 1,675 | 96.42% | 3.55% `[2.97%, 4.16%]` |
| 15 min | 4,515 | 2,260 | 1,673 | 95.42% | 4.46% `[3.70%, 5.24%]` |
| 30 min | 0 | 0 | 0 | Not estimable | No same-event future rows |
| 60 min | 0 | 0 | 0 | Not estimable | No same-event future rows |

The 15-minute offset has a modestly higher change rate than the 5-minute task,
but persistence remains above 95%. The frozen representation does not contain
same-event rows for 30- or 60-minute labels, so those horizons cannot be
evaluated from this task manifest. This is a data-coverage observation, not a
model result or a recommendation to change training on the already-used
validation set. Any horizon redesign needs a new clean evaluation cohort and a
predeclared event-aware metric.

Intervals are percentile 95% bootstrap intervals over frozen source groups
(5,000 replicates, seed 17). NOAA episode IDs are missing for some source
records; source groups are conservative proxies and do not prove all storms are
independent.

## Data-access integrity incident

The first implementation attempt failed closed when it found no same-event
support at 30 minutes. However, before performing that check, it bulk-read
`label_1d_class` at all 27,596 candidate row indices. This was an implementation
error: the candidate rows had not yet been filtered against the frozen event
and split identity. The run produced no output file, and its label values were
not logged, summarized, or used for model selection. The specific values were
nevertheless materialized in memory and must be treated as accessed.

An ID-only reconstruction of those candidate rows found:

| Frozen identity mapping | Candidate rows whose label values the failed attempt read |
|---|---:|
| Frozen train groups | 16,384 |
| Frozen validation groups | 2,115 |
| Other known frozen group | 0 |
| Event/group absent from the frozen split map or empty ID | 9,097 |

Therefore, validation labels were read during the failed attempt. The 9,097
unmapped rows cannot be tied to an allowed partition from the available split
receipt; it is not possible to certify that none belongs to a protected
partition. No sealed-audit artifact was explicitly opened, but sealed-data
non-access cannot be certified for those rows. Do not describe the related
source Zarr as wholly untouched or use the failed-attempt rows as blind
evidence. Keep all pre-existing metrics and artifacts unchanged.

The corrected successful attempt first read row IDs, retained only candidate
previous/future indices whose IDs matched the anchor's frozen train event, and
then read labels at 11,306 such train-only row indices. Its output is
`results.json` below. The corrected run itself read zero validation or
sealed-audit labels. Code now has a CPU regression test that rejects a future
row from a different event before label access.

## Reproduction and artifacts

- Corrected implementation: `scripts/pretrained_reuse/audit_subsevir_label_horizon_support.py`.
- Tests: `tests/test_audit_subsevir_label_horizon_support.py` (3 passed).
- Successful command:

```powershell
& C:\CodexArtifacts\pretrained-reuse-r2-active\zarr-reader-py311-v1\Scripts\python.exe -m scripts.pretrained_reuse.audit_subsevir_label_horizon_support --zarr C:/CodexArtifacts/pretrained-reuse-r2-active/sub-sevir-train.zarr --split C:/CodexArtifacts/pretrained-reuse-r2-active/sevir-catalog-split-overlap-20261201-attempt-01/source-group-split-attempt-02.json --source-manifest C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-patha-manifest-seed17-v1.json --output C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-label-horizon-audit-20261201-attempt-02/results.json --replicates 5000 --seed 17
```

- Zarr metadata SHA-256:
  `cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a`.
- Source task manifest SHA-256:
  `3adcaf1713a562772ff44ba0bbf15533c411eb187699b96d0764139745e46b4b`.
- Successful result SHA-256:
  `a7c5a0fc6690939f84f7353d774d9c79b7345effdc0e7e7f9c490824d4a7c2de`.
- Python 3.11.9, NumPy 1.26.4, Zarr 2.18.7, numcodecs 0.15.1, Blosc one
  thread. The corrected data pass took under four seconds; no model, feature
  extraction, media decode, training, GPU, or cloud compute was used.

See the [machine-readable receipt](../../manifests/pretrained_reuse/subsevir-train-horizon-audit-20261201.json).
