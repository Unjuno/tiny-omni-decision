# RoboCasa OpenDrawer frozen-feature Decision readout (2026-11-30)

## Scope and disposition

This is one CPU-only Path A feasibility run on the previously preflighted
RoboCasa OpenDrawer **pretrain** cohort. It fits small option scorers over
cached, frozen DINOv2-small video features, frozen MiniLM-L3 instruction and
option features, and a four-point robot-state history. Encoders/projector are
not trained. The task is a provisional three-way action-direction Decision;
this does not test speech, drawing, future prediction, closed-loop feedback,
general Omni quality, or product accuracy.

The target-human archive and sealed audit were not loaded. The 138-row
validation split had already been exposed to aggregate target/data-quality
inspection in the preceding preflight. It is development evidence and must not
be described as blind. No validation result here supports product promotion.

**Disposition:** this experiment does not justify the proposed multi-output,
cross-attention, or recurrent world-model branch yet. The current corpus has
one provisional action target and only two instruction strings; it has no
speech, drawing, or independently supervised future-state output. Adding
separate task losses without those labels would add architecture without
reliable learning signals. The next investment should improve task and group
coverage, freeze an action contract from training records, and resolve split
distribution shift before an architecture comparison.

## Frozen inputs and execution

- Source repository commit for the cached feature extraction: `ed127418f479655a18a5748348572111f399e934`.
- Scene split: seed 17; 79 train scene groups / 81 episodes and 20 validation
  scene groups / 21 episodes; zero scene-group crossings.
- Samples: 524 train and 138 validation, sampled without replacement from 662
  windows. The four state points and four video frames are at offsets
  `[-60,-40,-20,0]` frames; queries are one second apart at 20 Hz.
- Train class counts: negative-Y 178, neutral-Y 185, positive-Y 161.
  Validation counts: 57, 53, 28. Instruction mix also shifts: left/right
  counts are 246/278 in train and 39/99 in validation.
- Target: RoboCasa action component `action[6]`; values below `-0.05` map to
  `negative_y`, inside ±0.05 to `neutral_y`, above `+0.05` to `positive_y`.
  This boundary is exploratory, not preregistered; float32 boundary values
  receive a `1e-7` numerical tolerance.
- Frozen visual encoder: DINOv2-small, revision
  `ed25f3a31f01632728cabb09d1542f84ab7b0056`, 22,056,576 parameters.
- Frozen text encoder: MiniLM-L3, revision
  `4ca70771034acceecb2e72475f72050fcdde4ddc`, 17,389,824 parameters.
- Combined frozen encoder count: 39,446,400. Per-readout trainable parameters
  are shown below; the largest head has 151,681 parameters.
- Readouts share seed 17, AdamW (`lr=1e-3`, weight decay `1e-4`), batch size
  64, cross-entropy plus `0.2 * multiclass Brier`, and minimum validation NLL
  selection with `min_delta=1e-4`, patience 10, maximum 100 epochs. All
  normalizers are fit on train candidate features only.
- CPU training/evaluation of all four arms took 4.12 seconds after feature
  extraction. DINO/MiniLM feature extraction separately took 131.55 seconds
  on CPU. GPU use and compute cost: zero.
- Training windows contain only two instruction strings (left/right drawer).
  Validation contains 20 scene groups, below a useful basis for strong
  generalization claims. Operator identity is not present in source metadata.
  Per-video perceptual near-duplicate screening was not done.

## Validation comparison

| Readout | Trainable params | Selected epoch | Train Accuracy | Val Accuracy | Val balanced Accuracy | Val macro F1 | Val NLL | Val Brier | Val ECE-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Instruction only | 49,281 | 11 | 60.5% | 58.7% | 61.9% | 48.2% | 0.7852 | 0.5086 | 0.0070 |
| Video only | 123,009 | 6 | 85.5% | 56.5% | 56.7% | 57.9% | 0.8217 | 0.5228 | 0.1031 |
| State only | 28,801 | 47 | 71.2% | **65.9%** | **64.7%** | **64.7%** | **0.6878** | **0.4444** | 0.0152 |
| Video + state + instruction | 151,681 | 6 | 81.9% | 63.0% | 60.6% | 61.3% | 0.7395 | 0.4808 | 0.0896 |
| Equal-probability ensemble of the four readouts | — | fixed post-hoc mean | — | 64.5% | 63.5% | 63.7% | 0.7123 | 0.4532 | 0.0928 |

The video-only and joint arms show a train/validation gap and stop early under
validation NLL selection. State-only is the strongest single arm. The equal
probability ensemble improves over the joint readout but remains below
state-only on Accuracy and NLL. These are small, validation-selected
development results; the table is not a fresh unbiased estimate.

### Input interventions and uncertainty

On the selected joint checkpoint, zeroing state changes Accuracy from 63.0%
to 62.3%; zeroing instruction changes it to 46.4%; zeroing video changes it
to 58.7%. Shuffling video among validation examples with the same instruction
changes Accuracy to 54.3%. This suggests sensitivity to the input streams but
does not establish robust causal complementarity: interventions may be
out-of-distribution and the validation cohort is small.

Paired 2,000-replicate seed-17 scene-group bootstrap, reporting left-minus-
right differences:

| Comparison | Accuracy difference 95% percentile interval | NLL difference 95% percentile interval |
|---|---:|---:|
| Joint minus state-only | −11.3 to +5.8 pp | −0.0166 to +0.1242 |
| Equal ensemble minus state-only | −8.9 to +6.1 pp | −0.0308 to +0.0801 |

Both intervals span zero. There are only 20 validation groups; bootstrap
intervals are descriptive and post-selection. The preflight's train-only
grouped rule baselines (instruction majority 69.6%; instruction plus episode
progress 71.2%) remain materially stronger in accuracy, though they use a
different CV protocol and are not a directly matched model comparison.

## Reproducibility artifacts

Local outputs are outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\`:

- data/preflight attempt:
  `robocasa-open-drawer-data-preflight-20261130-attempt-01`
- frozen feature cache:
  `robocasa-open-drawer-patha-feature-cache-20261130-attempt-01`
- readout run:
  `robocasa-open-drawer-decision-20261130-attempt-01`

Key hashes:

- sample config: `51a55fc0a079a9640b3046000dadb5cfc1835473b5e60b3cac1d128cfa22676f`
- frozen feature cache: `941fa794f64a1aee23d815be1cd3492f4159057321077e8902422c399161034b`
- feature records: `0d46496b955941dd657f9edc6c111cf0b390fc633b26f229182360fdc7febbd7`
- run config: `10a5c77d1b7b61eaf828aafe78856fa149bee17fd432dfcb946b67fb040dbc47`
- run metadata and four-arm learning curves: `8345ce0c7ec65a71ce905ae3d9ebfb7f38235756c2ce8da2c4f5ae5fa99ddeb2`
- per-example four-arm validation predictions: `2bbb50808774e1380c1ead4ee3bd8a80835a8e286cb125c713636a300010a18c`
- equal-probability ensemble diagnostic: `99fc6b7d66f0acad9ca207a0bf5f59cd1414d7960e4cb7dde3e8a219dad77540`
- paired scene comparisons: `d7dd8ea7d5999f00673458192163ee2082a91584438c235f1db3279d16944eaf`

The attempt directory also stores each arm's best small readout, full
training-history JSONL, and per-example validation probabilities. No archive,
media, cache, or model weight is committed to Git.

## Next gate

Do not add cross-attention, xLSTM, PCGrad, task-specific generation losses,
extra model branches, or search hyperparameters from this result. First
improve the data contract: specify what a correct action option means using
training records only; sample additional independent scenes and varied
instruction/action contexts; audit temporal windows and near-duplicate videos;
and design an independent group split whose instruction and class coverage
are adequate. Then pre-register an input-aligned task and compare state-only,
video-only, text-only, early fusion, and a fixed output ensemble under the
same rows. A separate future-state or task-completion target would be needed
before testing a shared latent with task-specific losses or recurrent
world-state prediction.
