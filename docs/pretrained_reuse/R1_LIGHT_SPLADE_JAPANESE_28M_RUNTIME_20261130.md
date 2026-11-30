# R1 Light-SPLADE Japanese 28M checkpoint audit — 2026-11-30

## Result and decision

**Pinned-weight and CPU inference smoke: PASS. Task-quality gate: NOT MEASURED.**
The checkpoint is a technically viable compact Japanese retrieval encoder and
an Apache-2.0-declared candidate. It is not yet a Japanese Decision scorer or
a replacement for a task-tested text path. Keep it as a frozen-feature
candidate; do not train, promote, or claim quality from this audit.

The user's goal is a 100–200M-pre-quantization, locally executable multimodal
Decision model. Replacing the 36,705,536-parameter Ruri tower in the historical
four-tower arithmetic proposal with this 27,747,968-parameter model would yield
169,731,584 encoder parameters, saving 8,957,568 parameters. This is an
arithmetic projection only: it excludes the Decision head, does not measure a
full resident runtime/package, and still inherits the V-JEPA checkpoint's
unresolved exact-weight rights status. Keeping AST rather than Whisper for
audio would exceed 200M with this projection. This text-only audit does not
advance or pass the multimodal quality gate.

## Source, license, and exact revision

- Model: [`bizreach-inc/light-splade-japanese-28M`](https://huggingface.co/bizreach-inc/light-splade-japanese-28M/tree/64d8f31a2196074dbd5de7707bbe6f14be3ab985)
- Exact repository commit returned by the Hub API: `64d8f31a2196074dbd5de7707bbe6f14be3ab985`.
- The pinned model card declares Apache-2.0, 27,747,968 parameters, an 8-layer
  384-wide BERT architecture and Japanese-only optimization for mMARCO sparse
  retrieval. Its declared primary use is semantic search/document retrieval;
  it warns quality may vary outside mMARCO. These are model-card claims, not
  Decision quality evidence.
- The mMARCO dataset card at pinned repository commit
  `6d039c4638c0ba3e46a9cb7b498b145e7edc6230` describes multilingual translated
  MS MARCO passage-ranking data and declares Apache-2.0. We inspected only the
  card and license metadata, not dataset records or payloads.
- The model repository's downloaded `LICENSE` is retained and hashed below.
  This audit admits only this frozen checkpoint for research use under its
  declared license; no dataset examples or derivative weights were created.

## Real-weight and runtime verification

Downloaded to a new external artifact directory, without changing the global
Python environment or existing model caches:

`C:\CodexArtifacts\pretrained-reuse-r1\light-splade-japanese-28m-20261130-attempt-01\model`

The repository contains 8 files totaling 111,261,948 bytes. The F32
`model.safetensors` is 111,007,808 bytes, SHA-256
`4354b4cf64ca2a18eb60b38165a913365e74704457b6ad3f28631cebd769d0e1`.
The configuration is `BertForMaskedLM`, vocabulary 32,768, maximum position
embedding 2,048, hidden size 384 and 8 attention layers. The Japanese tokenizer
loaded as `BertJapaneseTokenizer` with the already installed `fugashi` and
`unidic-lite`; no package was installed or upgraded.

The exact `AutoModelForMaskedLM` loaded all checkpoint tensors from safetensors
on CPU (`torch 2.6.0+cu124`, `transformers 5.6.2`, Python 3.11.9), F32. Unique
parameter count was 27,747,968. Summing names with tied aliases gives
40,363,648, so the unique-parameter count is the correct architecture count.
For two fixed Japanese strings, the encoder produced finite `[2,11,384]`
hidden states and the full MLM head produced finite `[2,11,32768]` logits; the
combined first forward took 0.073 seconds with four CPU threads. This is a
plumbing smoke, not a latency benchmark.

The first exploratory `AutoModel` load emitted expected unused MLM-head and
randomly initialized pooler entries. That output was discarded; the final
audit uses the exact `AutoModelForMaskedLM` checkpoint and calls its loaded
`.bert()` encoder for hidden states, so the text feature path uses the
checkpoint's trained token embedding and Transformer layers without invoking
the large vocabulary head.

### File hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| `.gitattributes` | 1,519 | `11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361` |
| `config.json` | 582 | `6672c9ba8262345d62239c5b322f7e81a0fac2798ea2ca22e6bcbdcdd398f102` |
| `LICENSE` | 11,345 | `df9d3ab86bdfad3a47d08bae25b1f3ae85cab4c8b11387f22d57becae2a3840d` |
| `model.safetensors` | 111,007,808 | `4354b4cf64ca2a18eb60b38165a913365e74704457b6ad3f28631cebd769d0e1` |
| `README.md` | 7,483 | `88b6c1c3e1db1defef3483ea10d9f9e99e22a2d7d1e40a046ccc1d686f3cc06d` |
| `special_tokens_map.json` | 695 | `5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a` |
| `tokenizer_config.json` | 1,490 | `cc4e980d69c562ae2fc7035391a1131320aedc6657f2a54910addc91c2d7e03c` |
| `vocab.txt` | 231,026 | `5e9a696b0191b833cfdf8eefada01f41f23ccbd7e7746946864260b1cdd0a784` |

## Product relevance and next gate

This result supports one narrow R1 fact: a pinned, licensed compact Japanese
BERT-family weight can be loaded and used as a frozen token encoder locally.
It does not show that retrieval-trained sparse representations help
question-option discrimination, calibration, video/audio fusion, or the
95–98% per-task aspiration. Do not run another broad BERT sweep or reuse
exposed Japanese validation/test records. A matched Decision comparison would
need a newly admitted, source-grouped Japanese task and a frozen protocol;
data/task admission remains the priority.

No GPU was used. At the preflight snapshot the RTX 3080 showed 8,264/16,384 MiB
in use; the existing process was left untouched. No cloud compute or cost,
training, quantization, package assembly, publisher test, or sealed-audit access
occurred. Existing v1/v2, Teacher, media, feature caches, checkpoints and runs
were not changed.

The machine-readable file and individual hash records are stored outside Git
at `C:\CodexArtifacts\pretrained-reuse-r1\light-splade-japanese-28m-20261130-attempt-01\audit.json`.
