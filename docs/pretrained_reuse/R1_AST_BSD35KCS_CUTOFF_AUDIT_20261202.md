# AST pretrained-data cutoff screen for BSD35k-CS — 2026-12-02

## Decision

`CUTOFF_COMPATIBLE_ON_AVAILABLE_PROVENANCE; NOT A CONTENT-LEVEL OVERLAP PROOF`.

The already R1-audited Audio Spectrogram Transformer (AST) checkpoint is a
reasonable frozen audio-encoder candidate for a future BSD35k-CS development
comparison under DCASE 2026's April 1, 2025 Freesound upload cutoff. The pinned
Hub model identifies itself as fine-tuned on AudioSet, the original AST paper
and model were released in 2021, and the exact pinned Hub repository was
created in 2022 and last modified in 2023. No consulted source says this
checkpoint used BSD35k-CS or Freesound recordings uploaded after the cutoff.
This is a provenance screen, not a row-level training manifest and not proof
that no older/cross-posted audio is acoustically similar.

## Pinned evidence

- Checkpoint: `MIT/ast-finetuned-audioset-10-10-0.4593` at revision
  `f826b80d28226b62986cc218e5cec390b1096902`.
- Previously verified local state dict: 86,594,063 parameters; 346,404,948
  bytes; SHA-256
  `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d`.
- The pinned model card declares BSD-3-Clause and describes the weights as
  fine-tuned on AudioSet. The original AST repository describes AudioSet
  pretraining and identifies the model as the 2021 AST work.
- Read-only Hugging Face model metadata reports repository creation at
  `2022-11-14T18:41:48Z` and latest modification at `2023-09-06T14:49:15Z`.
  These timestamps are before the task cutoff, though they do not independently
  timestamp the underlying weight-training run.
- DCASE 2026 says its label-hidden evaluation sounds were uploaded after
  `2025-04-01`, and forbids their use directly or indirectly via pretrained
  models trained on post-cutoff Freesound data. The page says commonly used
  Freesound-based pretrained sources it names do not include such post-cutoff
  uploads. AST is described by its model publisher as AudioSet-trained, not as
  Freesound-trained.

## Limits and use boundary

Do not access the DCASE evaluation audio, metadata, labels or predictions to
validate this screen. Keep the DCASE evaluation route label-hidden. Include the
exact AST revision, training-data description and this provenance qualification
in any later experiment ledger. Per-file CC0/CC-BY licensing, BSD35k-CS
uploader-group splits, duplicate checks, creator-label noise, Decision task
construction and shortcut controls remain separate gates. Passing this screen
does not admit the current 744-file sorted prefix for fitting.

## Primary sources

- [DCASE 2026 Heterogeneous Audio Classification task and external-model cutoff](https://dcase.community/challenge2026/task-heterogeneous-audio-classification)
- [Pinned Hugging Face AST model card](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902)
- [Official AST repository and AudioSet recipe](https://github.com/YuanGongND/ast)
- [AST paper record](https://arxiv.org/abs/2104.01778)
- [Pinned model metadata API response](https://huggingface.co/api/models/MIT/ast-finetuned-audioset-10-10-0.4593)
