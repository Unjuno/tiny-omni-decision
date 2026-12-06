# VizWiz Path A saved-result reconciliation — 2026-12-07

## Scope

Recomputed the existing row-uniform and question-group-uniform Path A summary
from their saved prediction JSONL files and the previously frozen feature/label
cache. This was a CPU posthoc aggregation only: no model, image, publisher
validation/test annotation, or sealed audit was loaded; no fitting, inference,
checkpoint selection, or tuning occurred.

## Integrity and result

The output was written to
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-reconciliation-20261207-attempt-01\analysis.json`.
Its SHA-256 is
`ca4f43f419573570b3132607a07d04f73c0ebd1fa78e09b50bfca538d6c982e9`, matching
the byte-for-byte hash of the original posthoc summary. The script also
verified the unchanged input result hashes:

| Input | SHA-256 |
|---|---|
| Row-uniform run result | `f4c93e20727734818bc7c2b4cb0e1edbc5a016420916f458a11d5b37bae3a4b8` |
| Question-group-uniform run result | `986df15a9e15b4110078cffc16159eddeec3832d895db8965fff5c4c5e08caea` |
| Frozen feature metadata | `ec953b65ff8f62b07bc81a6aabfb5bbdf11f2a991bddc418ed72935fd02c299d` |

The reproduced row-uniform paired result remains 79.85% Accuracy, 0.4347 NLL,
0.2811 Brier, and 0.0079 ECE on 5,131 internal development rows. Its zero-image
control is 73.05% Accuracy and full image derangement is 65.82%. These are
selection-exposed development diagnostics. The 45.63% unanswerable-class
Accuracy and the epoch-2 best checkpoint remain the main data/learning limits;
this reconciliation does not strengthen the independent quality claim.

## CPU checkpoint reload parity

The existing `paired-best.pt` checkpoint was also reloaded on CPU against the
same 5,131 frozen development feature rows and compared with its saved GPU
predictions. The checkpoint SHA-256 is
`28bc2edfd806c670f5120947f7038c993eb2c4b69c724cdd7f2a9a5403d01c69`; the
saved-prediction SHA-256 is
`392f94f9d041cbecc029a0c2a745e81197ca635440d5531f006ad9d21a493a7f`.
Targets and row order matched exactly. Probabilities were not bitwise
identical across CPU/GPU, but max absolute delta was `3.2783e-7` and mean
absolute delta was `3.1175e-8`. Reloaded metrics were 79.85% Accuracy, 0.4347
NLL, 0.2811 Brier, 0.0079 ECE, 92.48% answerable Accuracy, and 45.63%
unanswerable Accuracy. No checkpoint selection or tuning was performed.
The parity record is
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-reload-parity-20261207-attempt-01\reload-parity.json`,
SHA-256 `7b90279af04283804ef62b85a344358e1c0ac365d39cd8768757e27d15565eb8`.

## Reproduction

From the repository root, with the project's `src` directory available on
`PYTHONPATH`, run `scripts/analyze_vizwiz_path_a_predictions.py` on the frozen
feature cache and the two existing run directories. Use a new output path for
each reproduction; do not overwrite the original artifacts.

See the full model/data protocol and limits in
[`R2_VIZWIZ_PATH_A_RESULT_20261129.md`](R2_VIZWIZ_PATH_A_RESULT_20261129.md).
