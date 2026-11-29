# R1 BERT-Mini runtime recheck — 2026-11-29

## Disposition

The exact BERT-Mini checkpoint selected for the already-completed
CommonsenseQA train-only experiment was fetched into a new, external artifact
directory and loaded again on CPU. The immutable revision and checkpoint hash
match the earlier run. This is a runtime/provenance recheck, **not a new R2
experiment**; no dataset rows, validation labels, publisher test, or sealed
audit were read, and no training was performed.

## Pinned source and files

- Model: `google/bert_uncased_L-4_H-256_A-4`
- Hub revision: `387825ce42dbb39b87911cdf8e383ee3b25184f8`
- The [pinned model card](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8)
  declares Apache-2.0 (`license: apache-2.0`). Its README identifies the BERT
  Miniature release and links the [official BERT project](https://github.com/google-research/bert).
- Pinned `pytorch_model.bin`: 45,088,961 bytes; SHA-256
  `01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4`; this
  equals the publisher's LFS object hash.
- `config.json`: 383 bytes; SHA-256
  `61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece`.
- `vocab.txt`: 231,508 bytes; SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.
- `README.md`: 4,617 bytes; SHA-256
  `d13a54d652a2a54fbbc50e063b465fb273295870867821e1b06baba1d49d68a9`.
- Local files are retained outside Git at
  `D:\CodexArtifacts\pretrained-reuse-r1\bert-mini-commonsenseqa-20261129-attempt-01\`.

## CPU runtime check

The read-only smoke used the installed environment without upgrading packages:
Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2, and
Hugging Face Hub 1.29.0. `CUDA_VISIBLE_DEVICES=-1` was set before process
start; `torch.cuda.is_available()` returned false and the loaded model was on
CPU.

`AutoTokenizer` loaded the pinned WordPiece vocabulary locally. `AutoModel`
loaded locally with remote code disabled and safetensors disabled (this
revision publishes a PyTorch `.bin`). The loaded encoder has 11,170,560
parameters. Two text pairs produced `last_hidden_state` shape `(2, 10, 256)`;
the measured load and forward times were 0.951 s and 0.102 s in this process.
The Transformers load report listed only the nine expected masked-language
model / next-sentence pretraining-head tensors as unexpected for `BertModel`;
the encoder tensors loaded without missing or shape-mismatched keys. This
report is expected when discarding task-specific pretraining heads and does
not itself show task quality.

## Data-first decision

The matching CommonsenseQA grouped train-only evaluation already exists in
[`R2_COMMONSENSEQA_BERT_MINI_FROZEN_RESULT_20261126.md`](R2_COMMONSENSEQA_BERT_MINI_FROZEN_RESULT_20261126.md)
and
[`R2_COMMONSENSEQA_BERT_MINI_LAST_LAYER_RESULT_20261126.md`](R2_COMMONSENSEQA_BERT_MINI_LAST_LAYER_RESULT_20261126.md).
It used 7,951 train questions and 1,790 validation questions across 440
held-out concepts, with alias-aware targets. Frozen BERT-Mini reached 31.79%
Accuracy / 1.5360 NLL; final-layer adaptation reached 31.40% / 1.5252. That
mixed, low result does not justify another BERT-family sweep. The benchmark
paper reports 88.9% human accuracy on its own protocol, so this dataset cannot
be used to substantiate the project's 95–98% aspiration even if it were solved
perfectly under the published reference.

The existing CommonsenseQA experiment remains task-specific text evidence.
The next R2 effort should admit and validate new source data with a suitable
target and independent groups, not rerun the exposed concept split or infer
multimodal quality from this text task.
