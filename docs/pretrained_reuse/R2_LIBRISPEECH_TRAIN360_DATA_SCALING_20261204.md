# LibriSpeech train-clean-360 Path A data scaling result

## Scope

This experiment tests whether adding unique, speaker-held-out LibriSpeech speech examples improves the existing frozen-feature audio-plus-text transcript-choice task. It is not a general multimodal result. The task takes one audio clip and four supplied transcript candidates and returns option probabilities. The encoders stayed frozen; only small decision readouts and the auxiliary phoneme CTC output were trained. No image, video, sensor, generation, or open-ended JSON task was measured.

The new 360-hour source was chosen to test the data hypothesis before changing the pretrained encoders or enlarging the readout. The old train-clean-100 dataset, checkpoints, feature cache, and all sealed-audit contents were left unchanged. The sealed-audit speaker IDs were used only to freeze the speaker assignment; their transcript files and media were not read. No sealed-audit evaluation was run.

## Data provenance and quality gates

The source is OpenSLR SLR12 LibriSpeech train-clean-360, identified by archive MD5 `c0e676e450a7ff2f54aeade5171606fa` and SHA-256 `146a56496217e96c14334a160df97fffedd6e0a04e66b9c5af0d40be3c792ecf`. The source is recorded as CC BY 4.0. CMUdict was pinned to revision `74790861f652b15e4ac49015a90074ad62a27690`; dictionary SHA-256 is `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`.

Speaker grouping with seed 17 produced 644 train, 138 validation, and 139 sealed-audit speakers. The resulting JSONL hashes are:

| Split | Rows selected | SHA-256 |
| --- | ---: | --- |
| Train | 16,287 before encoder input-length filtering | `e6b60a9e690d04b6764d5a370cd1aeb26cb4abf5943b806e59b676f8875c8ace` |
| Validation | 4,066 before encoder input-length filtering | `e68bad11b70ec3f0f07ac982abfa3f4bf817730e4af076b4d77d373b8a7505f5` |

The split builder removed normalized transcript duplicates and any text already present in the old train-clean-100 train/validation choices. It checked media hashes against old train/validation target assets and checked speaker, normalized-target, and media-asset disjointness between train and validation. It selected 20,353 unique underlying target-audio assets with 247,886.4 seconds of audio (68.86 hours). Hard-negative matching used a 4,096-item candidate pool per split; 16,287/16,384 train and 4,066/4,096 validation targets obtained three eligible hard negatives. It did not duplicate examples to fill the shortfall.

CMUdict coverage was the main data limitation. Of 72,757 raw train utterances, 28,328 (38.94%) had at least one OOV word; of 15,668 validation utterances, 5,773 (36.85%) did. OOV token rates were much lower: 1.676% in train and 1.606% in validation. Thus the row loss mostly affects utterances containing uncommon names or words, while most word tokens remain represented. After all transcript filtering, the selected targets were 16,287 train / 4,066 validation. A later shared encoder input limit of 64 tokens removed 1,224 train and 167 validation rows, leaving 15,063 train examples and 3,899 paired validation examples per negative condition. All three arms used the same train sample order; each consumed 65,500 example occurrences, 15,063 unique examples, and at most five occurrences per example over 2,048 optimizer updates. This is repeated optimization over a finite dataset, not 65,500 unique examples.

The complete dataset manifest SHA-256 is `98c24bb38a9c60f0a16642d28101a2cd91b6dc9f804c0da86330e8f4faf9f59e`. The selected train/validation ID-order hashes are `37d612456c49284e1ad2b9dc904798540aa594a797c1d86b386a2935e6f3801c` and `8d48c21e28813a2e0723afdb3aa4e578e6459ff8d4b6108678f8ba007255bb51` respectively.

## Fixed models and run

Source commit: `66092569554b3b045e2e3afd0446e5e4e2c33cd7`. The audio encoder is Whisper-tiny at revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`; the text encoder is paraphrase-MiniLM-L3-v2 at revision `4ca70771034acceecb2e72475f72050fcdde4ddc`. Together they contain 55,150,464 frozen parameters and 220,631,160 frozen weight bytes. Decision readouts contain 196,865 or 220,205 trainable parameters. Total model parameters are 55,347,329 or 55,370,669. The larger arm adds a phoneme CTC output, whose initial training-only gradient ratio rule selected auxiliary weight 0.0033164.

All three arms used seed 17, batch size 32, 2,048 optimizer updates, 256-update validation intervals, AdamW with learning rate 0.001 and weight decay 0.0001, cosine decay over the full run, and best-checkpoint selection by hard-negative validation NLL. No early stopping was used. The CTC arm selected step 1,536; the other two arms selected step 2,048. This is one seed. The selected checkpoints and the final checkpoints are distinct when the selected step was earlier.

The three readouts were initialized for this run with seed 17; no train-clean-100 or earlier train-clean-360 readout was used as a warm start. Frozen encoder features were cached separately and reused. The reference evaluation and new training commands were:

```powershell
python scripts/train_librispeech_multitask_decision.py `
  --dataset-dir D:\CodexArtifacts\librispeech-multitask-decision-train360-20261204-attempt-01\dataset-v1 `
  --corpus-root D:\CodexArtifacts\librispeech-train-clean-360-extracted-20261204-attempt-01 `
  --audio-model C:\CodexArtifacts\pretrained-reuse-r2\models\audio-whisper-tiny `
  --text-model C:\CodexArtifacts\pretrained-reuse-r2\models\text-minilm-en `
  --output-dir D:\CodexArtifacts\librispeech-multitask-decision-train360-20261204-attempt-01\training `
  --seed 17 --max-steps 2048 --batch-size 32 --eval-interval 256 `
  --learning-rate 0.001 --phoneme-weight 0.2 --device cuda `
  --frozen-feature-source D:\CodexArtifacts\librispeech-multitask-decision-train360-20261204-attempt-01\reference-eval
```

The fixed-reference run used `--evaluate-only --evaluate-reference-checkpoints D:\CodexArtifacts\librispeech-multitask-decision-v0\attempt-02` with the same dataset, encoders, device, and cached features. The checked-in config is a provenance record; the command-line arguments and effective config hash identify the executed run.

The fixed train-clean-100 checkpoints were evaluated once on the exact same 3,899 train-clean-360 hard-negative validation IDs. They were not retrained or selected on this new corpus. The comparison is development validation and is selection-affected for the new run; it is not an independent or blind audit. Per-row predictions were paired by ID. The between-run difference was bootstrapped by speaker (138 speaker groups, 10,000 resamples, seed 17).

## Results on the same hard-negative validation IDs

| Model / selection | Accuracy | NLL | Brier | ECE (15 bins) |
| --- | ---: | ---: | ---: | ---: |
| Old fixed train-clean-100 CTC + cross-attention log-probability pool | 0.98410 | 0.05892 | 0.02778 | 0.01346 |
| New train-clean-360 cross-attention + CTC log-probability pool, selected step 1,536 | 0.99820 | 0.01079 | 0.00371 | 0.00727 |

Paired speaker bootstrap, new minus old: Accuracy `+0.01411` (95% percentile interval `[+0.00993, +0.01868]`); NLL `-0.04812` (`[-0.05833, -0.03874]`); Brier `-0.02406` (`[-0.02987, -0.01859]`); ECE `-0.00651` (`[-0.00991, -0.00293]`). These intervals describe resampling uncertainty over the observed validation speakers; they do not remove checkpoint-selection effects or establish performance on unseen sources.

The improvement is branch-specific. The new cross-attention-only model scored 0.96615 Accuracy / 0.09006 NLL / 0.04922 Brier / 0.01360 ECE, compared with the old fixed cross-attention checkpoint at 0.96948 / 0.09562 / 0.04775 / 0.01550. Accuracy and Brier did not improve for that arm. The new pooled-only model reached 0.85047 / 0.39282 / 0.21743 / 0.02947, compared with 0.82175 / 0.47143 / 0.26067 / 0.02053. The CTC transcript branch alone reached 1.00000 Accuracy but had ECE 0.03570; combining it with cross-attention raised ensemble accuracy while tempering the CTC branch's calibration. Do not interpret the best pooled result as evidence that all architecture arms improved.

## Runtime and artifacts

The run completed on an NVIDIA GeForce RTX 3080 Laptop GPU with 16 GiB, Python 3.11.9, PyTorch 2.6.0+cu124, and Transformers 5.6.2. Training was local; no paid compute was used. The largest arm used 640,972,800 bytes peak allocated CUDA memory. Total experiment wall time reported by the run was 11 minutes 17 seconds, including evaluation. Dataset construction took 5,045 seconds of CPU time. The run's effective-config SHA-256 is `f123995f2df744f995a417d4b9d4f005f5b6fba5cc3f1e86e17fac857c1107c1`; the source config SHA-256 is `ef00e8c695e855c924e411247619302092b8727220f711738c596b89b6d9f6c5`.

Local run artifacts are under `D:\CodexArtifacts\librispeech-multitask-decision-train360-20261204-attempt-01`. The read-only source archive is under `D:\CodexArtifacts\librispeech-train-clean-360-acquisition-20261204-attempt-02`; the extracted corpus is under `D:\CodexArtifacts\librispeech-train-clean-360-extracted-20261204-attempt-01`. Model weights, audio, extracted media, feature caches, and per-example prediction files remain outside Git. The existing train-clean-100 run and checkpoints were not changed.

## Interpretation and next data work

This supports a narrow statement: on this transcript-choice task, adding a larger speaker-disjoint pool and the CTC transcript branch produced a strong improvement on the new hard-negative validation cohort. It does not isolate data scaling from auxiliary-objective effects, because this run includes multiple arms and the strongest result is an ensemble. It also does not establish the proposed 95–98% quality across text, image, video, audio, and sensors.

The next data gate should audit *difficulty and representativeness*, not merely add more hours from the same audiobook domain. Retain hard-negative constraints, stratify fixed predictions by target duration, transcript length, phoneme similarity, speaker, and rare-word/OOV category, and screen a rights-cleared second audio source with different recording and language content before training on it. Freeze that cohort and all metrics before fitting. For the broader product goal, separately admit source-disjoint task data for image, video, and genuine multimodal inputs; LibriSpeech cannot answer those questions. Keep the current corpus and selected checkpoints immutable as a baseline.

## Status

Path A audio-plus-text implementation and one measured data-scaling run are complete. General multimodal R2, an independent external audio-source evaluation, sealed audit, product-size/compression gates, and the broader text/image/video/audio quality objective remain open. No product promotion or ternary quantization was performed.
