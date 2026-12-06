# VizWiz frozen-feature Path A result — 2026-11-29

## Scope

This is one task-specific Path A diagnostic: predict the publisher's binary
answerability label from the question and, where available, the image. It emits
probabilities over the fixed JSON option order
`["unanswerable", "answerable"]`. It is not a general Decision benchmark and
does not test audio, video, sensor inputs, temporal reasoning, generated speech,
drawing, or motor outputs.

The [official VizWiz VQA page](https://vizwiz.org/tasks-and-datasets/vqa/)
describes 20,523 training image/question pairs, their annotation protocol, and
the dataset's CC BY 4.0 terms. The [pinned DINOv2-S model card](https://huggingface.co/facebook/dinov2-small/blob/ed25f3a31f01632728cabb09d1542f84ab7b0056/README.md)
declares Apache-2.0. The [pinned DeBERTa model card](https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33/blob/262ae02f29173eec1c250f90804dc7edc677dcff/README.md)
declares MIT; its training corpora were not re-downloaded or independently
re-audited. Existing checkpoint and runtime review records are
[DINOv2-S R1](R1_DINOV2_SMALL_20261012.md) and
[DeBERTa-xsmall R1](R1_DEBERTA_XSMALL_20261012.md).

No publisher validation or test annotations were loaded. No sealed audit,
quantization, recovery training, or product promotion was performed. Validation
below is development data and was used to choose each best checkpoint by NLL.

## Pinned data and split

- Publisher train annotations: 20,523 rows, SHA-256
  `f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351`.
- Official train image archive: 11,298,421,598 bytes, ETag
  `"2a1703b5e-59afdc1e58080"`, SHA-256
  `f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74`.
- All 20,523 annotation-referenced JPEGs passed CRC, decode, format, and exact
  byte-hash checks. There are 3,431 additional ZIP members with no publisher
  train row (IDs 20000–23430); their payloads were not read and they were never
  used.
- Exact-byte duplicate images: 355 groups / 776 image references, or 20,102
  unique media assets.
- Frozen split seed: `vizwiz-train-source-group-seed17-v3`. Rows sharing a
  normalized question or exact image hash stayed together. Question, image
  reference, and exact-media overlap are all zero.

| Split | Rows | Question groups | Unique media assets | Answerable / unanswerable | Largest question group | Effective groups, row-weighted |
|---|---:|---:|---:|---:|---:|---:|
| Train | 15,392 | 8,843 | 15,081 | 11,243 / 4,149 | 2,965 | 25.69 |
| Internal validation | 5,131 | 1,169 | 5,021 | 3,748 / 1,383 | 262 | 99.20 |

There are 363 train and 187 validation question groups containing both
answerability labels. This makes question text alone insufficient for those
groups and provides a concrete reason to check image use. Effective group count
is a concentration diagnostic, not an independent sample size.

Crowd annotations also show target ambiguity: strict-majority label conflicts
number 49 in train and 6 in internal validation; exact 5–5 ties number 748 and
244 respectively. The conflict validation subset is too small for a stable
quality estimate. These figures do not justify dropping examples.

## Frozen features and model budget

Both pretrained encoders were loaded locally with remote code disabled and
kept frozen. Their weights and revisions were rechecked before extraction.

| Component | Revision / weight SHA-256 | Parameters used | Feature |
|---|---|---:|---|
| `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` / `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` | 22,056,576 | CLS plus 16 spatial cells, each 384 dimensions |
| `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` | `262ae02f29173eec1c250f90804dc7edc677dcff` / `56b89067a4e60362f498f39b7067020911618fad37d64fa23a5f959a04fd4080` | 70,682,112 | Question CLS, 384 dimensions |
| Trainable readout | one-way question-to-image cross-attention, learned two-way gate, 2-class head | 563,588 | Frozen encoders plus small answerability Decision |
| **Total before quantization** |  | **93,302,276** | Below the 200M parameter ceiling; no quantization was run |

The audited DeBERTa sequence-classification checkpoint has 70,830,722 total
parameters; the deployed frozen `AutoModel` encoder has 70,682,112. The expected
unused `classifier.{weight,bias}` and `pooler.dense.{weight,bias}` keys were the
only ignored checkpoint tensors. Missing or mismatched encoder tensors fail the
extractor. The readout is intentionally one-way and task-specific; this is not
the proposed bidirectional multimodal tree or a set of modality-specific
generation losses.

Feature extraction processed only 20,102 unique annotated image assets and
10,571 exact question strings. Raw image pixels and question strings were not
written to the artifact; the external cache stores 17×384 image features,
384-dimensional question features, split indices, labels, and hashes.

## Fixed experiment conditions

- Seed 17; AdamW, learning rate `1e-3`, weight decay `1e-4`; batch size 128.
- Eight complete epochs per variant. Each epoch visits all 15,392 train rows
  once; no data augmentation or repeated sampling.
- Same 563,588-parameter readout, train/validation split, feature cache, and
  optimizer settings for text-only, image-only, and paired inputs.
- A second paired run changed only the loss weighting: each normalized-question
  group had equal total train weight, while still consuming every training row
  once per epoch.
- Each variant retained its minimum-validation-NLL checkpoint and its final
  epoch checkpoint. All best checkpoints selected epoch 2. Training continued
  through epoch 8 to measure the curve.
- The row-uniform control was replayed under the final script. All six best and
  final checkpoint hashes matched its prior valid run byte-for-byte.

## Validation results

Accuracy, NLL, multiclass Brier, and 15-bin ECE use all 5,131 validation rows.
The constant-prior ECE is near zero because the split was label-stratified; it
is not meaningful learned calibration.

| Condition | Accuracy | NLL | Brier | ECE-15 | Answerable accuracy | Unanswerable accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Constant train prior | 0.7305 | 0.5828 | 0.3938 | 0.00002 | 1.0000 | 0.0000 |
| Text-only readout | 0.7307 | 0.5611 | 0.3777 | 0.0216 | 1.0000 | 0.0007 |
| Image-only readout | 0.7866 | 0.4589 | 0.2969 | 0.0102 | 0.9141 | 0.4411 |
| Paired, row-uniform | **0.7985** | **0.4347** | **0.2811** | **0.0079** | **0.9248** | 0.4563 |
| Paired, zero image features | 0.7305 | 0.6993 | 0.4439 | 0.1741 | 1.0000 | 0.0000 |
| Paired, shuffled image features | 0.6582 | 0.7036 | 0.4695 | 0.1332 | 0.8306 | 0.1909 |
| Paired, equal question-group loss | 0.7915 | 0.4688 | 0.3014 | 0.0430 | 0.9189 | 0.4461 |

The paired gate's mean weight was 0.739 for image and 0.261 for question. The
zero-image comparison removes cached image features; it is an input ablation,
not an evaluation of a separately trained no-image architecture. Shuffling
uses a deterministic full derangement: all 5,131 validation rows receive a
different image asset while question, label, and row remain fixed.

Paired minus zero-image row Accuracy was +6.83 points (normalized-question
cluster bootstrap 95% interval +4.94 to +8.74); paired minus shuffled-image
Accuracy was +14.05 points (95% interval +12.31 to +15.80). Corresponding NLL
deltas were −0.2645 (−0.3064 to −0.2231) and −0.2686 (−0.2931 to −0.2459).
Each interval used 1,000 paired resamples of 1,169 normalized-question groups,
seed 17. Because the same validation set selected epoch 2, these are
development-set diagnostics, not blind uncertainty intervals or independent
test evidence.

Giving each question group equal train-loss weight did not help. It reduced
row Accuracy by 0.70 points and worsened NLL from 0.4347 to 0.4688. Equal-group
validation Accuracy/NLL were 73.70% / 0.5344, below row-uniform paired
75.27% / 0.5180. The proposed weighting reduced the largest example weight
range from uniform 1.0 to 0.000587–1.7406, but did not improve the objective.
This policy is rejected for now.

Question-group macro metrics expose how row repetition changes the headline:

| Condition | Row Accuracy / NLL | Equal-question-group Accuracy / NLL |
|---|---:|---:|
| Text-only | 73.07% / 0.5611 | 67.28% / 0.6171 |
| Image-only | 78.66% / 0.4589 | 73.07% / 0.5484 |
| Paired, row-uniform | 79.85% / 0.4347 | 75.27% / 0.5180 |
| Paired, zero image | 73.05% / 0.6993 | 67.20% / 0.7599 |
| Paired, shuffled image | 65.82% / 0.7036 | 59.76% / 0.7788 |
| Paired, equal question-group loss | 79.15% / 0.4688 | 73.70% / 0.5344 |

For the row-uniform paired model, the 4,881 crowd-agreement validation records
scored 81.7% Accuracy / 0.407 NLL; 244 tie records scored 44.7% / 0.975. The
six conflict records scored 33.3% and are too few to interpret. The `other`
answer type reached 92.9% Accuracy, while the 1,383 `unanswerable` records
reached 45.6%. The main weakness is therefore the negative/unanswerable class
and ambiguous-label portion, not evidence that the image tower is unused.

## Learning curves and overfitting

All modes selected epoch 2 by the fixed minimum-validation-NLL rule. Train CE
continued falling while validation NLL rose afterward:

| Mode | Epoch-2 train CE / validation NLL | Epoch-8 train CE / validation NLL |
|---|---:|---:|
| Text-only | 0.5483 / 0.5611 | 0.5318 / 0.5693 |
| Image-only | 0.4549 / 0.4589 | 0.1234 / 0.9768 |
| Paired, row-uniform | 0.4214 / 0.4347 | 0.1287 / 0.7988 |
| Paired, equal question-group loss | 0.5199 / 0.4688 | 0.1594 / 0.8489 |

This is clear overfitting for image-only and paired runs. The model did not
benefit from extending the selected checkpoint to the final epoch. No larger
rank, broader adapter, projector, or modality encoder was tested; these curves
do not justify adding capacity.

## Runtime and artifacts

Local runtime: Intel i7-12700H, Windows 11 Home, Python 3.11.9, PyTorch
2.6.0+cu124, Transformers 5.6.2, Pillow 10.4.0, NVIDIA RTX 3080 Laptop GPU
(16 GiB). Frozen feature extraction took 827.32 seconds (13m47s), CUDA peak
290,109,952 bytes; row-uniform readout runs took 41.87, 44.00, and 26.29
seconds; equal-group readout took 26.07 seconds. Total local GPU execution was
965.55 seconds (16m06s), including the first serialization-fault replay. Cloud
compute and cost: none / $0. The validation feature cache was 284,074,918 bytes.

The first readout output trained successfully but emitted non-standard JSON
`NaN` for class-specific accuracy on a subgroup with no examples of that class.
Its artifacts are preserved as attempt 01. Serialization was fixed to write
JSON `null`; attempt 02 produced the same weights. Attempt 03, under the final
training CLI, reproduced all six attempt-02 checkpoint SHA-256 values exactly
and is the row-uniform reference used here.

| Artifact | External path | SHA-256 |
|---|---|---|
| Frozen split manifest | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\manifest.json` | `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f` |
| Feature metadata | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-features-20261129-attempt-01\feature-metadata.json` | `ec953b65ff8f62b07bc81a6aabfb5bbdf11f2a991bddc418ed72935fd02c299d` |
| Row-uniform selected run result | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-readout-20261129-attempt-03\result.json` | `f4c93e20727734818bc7c2b4cb0e1edbc5a016420916f458a11d5b37bae3a4b8` |
| Row-uniform paired best readout | same directory, `paired-best.pt` | `28bc2edfd806c670f5120947f7038c993eb2c4b69c724cdd7f2a9a5403d01c69` |
| Group-uniform selected run result | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-group-balanced-20261129-attempt-01\result.json` | `986df15a9e15b4110078cffc16159eddeec3832d895db8965fff5c4c5e08caea` |
| Group-uniform paired best readout | same directory, `paired-best.pt` | `dbdb8bd55c01dcb201cc6a8a02af697aa9e6fa6db7169cf7434c94ebfa69c6e1` |
| Row/group posthoc analysis | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-analysis-20261129-attempt-01\analysis.json` | `ca4f43f419573570b3132607a07d04f73c0ebd1fa78e09b50bfca538d6c982e9` |

Feature arrays, all predictions, both final checkpoints, and per-epoch histories
remain outside Git. The local implementation is in source commit
`d4c4c3e94e92c2c96d4125d61d56487eec29cff3`; preceding archive/split handling is
in `a2c21accfeff3689888684561036ea5b1d21c321`.

## Conclusion and next data gate

Image information is materially used: image-only beats the text-only prior,
and paired predictions degrade under both zero and shuffled image controls.
That is useful evidence for this answerability task. It is not evidence for
95–98% generalized Decision quality. Paired row Accuracy is 79.85%, equal-group
Accuracy is 75.27%, unanswerable Accuracy is 45.63%, and the chosen checkpoint
shows overfitting after epoch 2.

Do not respond to this result with a larger encoder or another broad BERT sweep.
First identify why unanswerability labels are ambiguous and how often the image
actually resolves them. Keep the complete validation set. Next data work should
seek independently adjudicated answerability or a different image+question
Decision task with clearer targets, while preserving every original example
for evaluation. Reassess architecture only after that evidence.
