# sub-SEVIR lightning label-transition audit — 2026-12-01

## Scope

This is a train-only data diagnostic for the frozen source-group sub-SEVIR
corpus. It asks how often the binary lightning label at each target row differs
from the immediately preceding row in the same event. It does not read feature
arrays, validation or sealed-audit labels, predictions, or checkpoints. It is
not model validation and its persistence accuracy must not be compared with the
previous model's validation accuracy.

The audit read `id` and `label_1d_class` only at the 9,032 frozen train target
rows and their within-event predecessors. It verified the split receipt's
train/validation disjointness by group, event, and sample ID and verified each
pair belongs to the declared source event. The source-group split has 1,675
train groups; its known limitation is that NOAA episode IDs are missing for
some samples, so storm independence is not fully provable.

## Frozen inputs

| Input | SHA-256 |
|---|---|
| Train sample IDs, newline-delimited | `0b088742707a23c8c2b61867dfae54365f7e8cf952a5ae4e7effb73a119c255a` |
| Source-group split receipt | `2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7` |
| Source task manifest | `3adcaf1713a562772ff44ba0bbf15533c411eb187699b96d0764139745e46b4b` |
| Zarr `.zmetadata` | `cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a` |

There were 9,032 unique target rows across 2,265 events and 1,675 source
groups. Previous and target label positive rates were 45.12% and 45.04%.

## Transition counts

| Previous → target | Windows | Groups with transition | Events with transition |
|---|---:|---:|---:|
| 0 → 0 | 4,799 | 1,036 | 1,269 |
| 0 → 1 (onset) | 158 | 132 | 138 |
| 1 → 0 (cessation) | 165 | 142 | 152 |
| 1 → 1 | 3,910 | 734 | 1,041 |

The fixed last-label persistence rule therefore matches 96.42% of these train
targets. Only 3.58% change (1.75% onset and 1.83% cessation, sample-weighted).
The source-group macro change rate is 3.55%, with a 95% percentile bootstrap
interval of 2.96%–4.16% (5,000 source-group resamples, seed 17). Macro onset is
1.70% (1.40%–2.02%); macro cessation is 1.85% (1.53%–2.18%).

## Interpretation

The label is highly persistent in this train corpus. A raw next-step accuracy
objective can consequently score well by predicting no change and underweight
rare onset/cessation events. Report event-conditioned metrics and compare with
the persistence baseline if this target is used. The result does not show that
the dataset is unusable, nor that a learned recurrent or latent dynamics model
cannot improve on persistence. It says a generic accuracy number is insufficient
to establish temporal decision quality. This is evidence for the user's
data-first concern: target construction and event coverage need scrutiny before
adding output branches, cross-attention, or recurrent capacity.

## Reproduction and limits

- Source code commit: `2e12c67190563e1c1c1f2e3d4c8c630f2de54067`.
- Command: `python scripts/pretrained_reuse/audit_subsevir_lightning_transitions.py --zarr C:/CodexArtifacts/pretrained-reuse-r2-active/sub-sevir-train.zarr --split C:/CodexArtifacts/pretrained-reuse-r2-active/sevir-catalog-split-overlap-20261201-attempt-01/source-group-split-attempt-02.json --source-manifest C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-patha-manifest-seed17-v1.json --output C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-lightning-transition-audit-20261201-attempt-01/results.json`.
- Python 3.11; NumPy 2.1.3; Zarr 2.18.7; numcodecs 0.15.1; CPU only; 5,000 source-group bootstrap replicates; seed 17.
- Result SHA-256: `424247a7784dbe6e633e7e964df4ae25a508d78120b37033b3fc13b303665d3a`.
- CPU tests: 3 passed; Ruff clean. No model or media training was performed; no GPU or cloud compute used.
- No held-out, blind, or product-performance claim follows from this train-only audit.

See the [machine-readable receipt](../../manifests/pretrained_reuse/subsevir-lightning-transition-audit-20261201.json).
