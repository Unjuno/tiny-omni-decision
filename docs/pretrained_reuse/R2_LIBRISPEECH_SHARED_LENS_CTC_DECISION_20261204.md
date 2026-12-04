# R2 LibriSpeech shared-latent Decision comparison — 2026-12-04

## Result and scope

This experiment tests whether a small shared audio/text cross-attention readout
benefits from a second, task-specific phoneme CTC objective and whether its
separate transcript-scoring output is useful in an ensemble. It is a narrow
English audiobook transcript-choice task. It is not evidence of general
multimodal reasoning, audio-video fusion, world modeling, or the 95–98% product
goal. No product checkpoint was promoted and no sealed-audit example or label
was loaded.

The strongest result is the equal log-probability pool of the shared
cross-attention decision output and its CTC transcript-scoring output: **98.29%
Accuracy / 0.0537 NLL / 0.0278 Brier / 0.0138 ECE** on 1,875 hard-negative
validation questions. The cross-attention-only checkpoint reached **97.49% /
0.0642 / 0.0364 / 0.0107** on the same IDs. This is validation-selected,
single-seed development evidence, not a blind test.

Two pre-training failures were preserved and corrected before attempt 02. The
first dataset build stopped while serializing distractors because the hard
matcher returns a `DistractorMatch` without a phoneme field; the corrected
builder resolves each candidate ID back to its pinned transcript record and
produced a separate `dataset-v1`. The first training attempt extracted and
saved frozen features, then stopped before any optimizer update because CMUdict
emits `#`, `foreign`, and `french` tags for some names. Those are now explicit
CTC symbols with regression tests. The original feature cache was hash- and
key-checked and reused; failed outputs were retained and not overwritten.

The auxiliary objective did **not** improve the CTC model's own decision head:
its selected hard-negative accuracy was 94.08%, below cross-attention CE at
97.49%. The CTC transcript branch itself was nearly perfect but less calibrated
(99.95% Accuracy, 0.0729 NLL, 0.0089 Brier, 0.0684 ECE). Ensembling the two
outputs recovered a higher Accuracy and better NLL/Brier/ECE than either
branch alone. This supports testing output ensembling for this task; it does
not show that arbitrary parallel branches will help.

## Source, data, and integrity

- Speech source: [OpenSLR SLR12 LibriSpeech](https://www.openslr.org/12/),
  official `train-clean-100` split, CC BY 4.0. The downloaded 6,387,309,499-byte
  archive matched the published MD5 `2a93770f6d5c6c964bc36631d331a522`; SHA-256
  `D4DDD1D5A6AB303066F14971D768EE43278A5F2A0AA43DC716B0E64ECBBBF6E2`.
- Pronunciations: CMUdict revision
  [`74790861f652b15e4ac49015a90074ad62a27690`](https://github.com/cmusphinx/cmudict/tree/74790861f652b15e4ac49015a90074ad62a27690),
  dictionary SHA-256
  `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`; pinned
  license receipt SHA-256
  `bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a`.
- Transcript parsing found 28,539 utterance IDs from 251 speakers. The pinned
  dictionary covered 17,706 utterances; 10,833 utterances containing at least
  one OOV word were excluded from **all** arms, including the CE-only arms.
  There were zero malformed rows, two duplicate normalized target strings
  removed, zero duplicate media hashes removed, and 17,706 distinct media
  hashes. This dictionary-coverage reduction is a substantial data limitation.
- Splitting was deterministic at speaker level with seed 17: 175 train, 38
  validation, and 38 identity-only sealed-audit speaker groups. After global
  normalized-target deduplication there were 12,448 train, 2,674 validation,
  and 2,582 sealed-audit source rows. The sealed file contains only identity
  counts and hashes; it was not read by the trainer.
- Hard distractors are from different speakers and chapters, differ by at most
  one word, share vocabulary, and have at least 0.65 normalized character
  length ratio. Top candidates are ranked by CMU phoneme-sequence similarity,
  vocabulary Jaccard, then length. Random distractors use the same split and
  exclude the hard candidates. Each target has the same correct-option position
  in hard and random conditions. This is a deterministic proxy for difficulty,
  not a human ambiguity annotation.
- Generated pairs: 8,145 train and 2,027 validation targets had both conditions;
  47 train and 21 validation targets lacked three hard distractors. A frozen
  64-token option limit removed a further 651 train and 152 validation rows.
  The effective training set is 7,494 unique examples / media assets across 175
  speakers; validation is 1,875 examples / assets across 38 speakers. Train and
  validation have zero speaker, utterance ID, normalized target, and media-hash
  overlap.
- The archive download from an OpenSLR-listed mirror took 12m13s; safe extraction
  took 1,506.4s. Full-file format/hash screening plus hard/random candidate
  construction took about 44m05s on CPU. The deterministic candidate matcher
  currently scans up to 10,240 targets × 4,096 candidates per condition, so
  candidate preparation—not GPU training—was the longest single phase.
- Dataset build command:

  ```powershell
  python scripts/prepare_librispeech_multitask_decision.py `
    --dataset-root 'D:\CodexArtifacts\librispeech-train-clean-100-extracted-20261204' `
    --cmudict 'C:\CodexArtifacts\pretrained-reuse-r2\librispeech-dev-clean-hardneg-v0\cmudict.dict' `
    --cmudict-license 'C:\CodexArtifacts\pretrained-reuse-r2\librispeech-dev-clean-hardneg-v0\cmudict-LICENSE' `
    --archive 'D:\CodexArtifacts\librispeech-train-clean-100-source-screen-20261204\train-clean-100.tar.gz' `
    --output-dir 'D:\CodexArtifacts\librispeech-multitask-decision-v0\dataset-v1' `
    --seed 17 --train-targets 8192 --validation-targets 2048 --candidate-pool-size 4096
  ```
- Dataset-manifest SHA-256:
  `c27815109a4d2a59277380c0528c50370cf36b9af84ea81d3557401c441c2fd2`.
  Train JSONL SHA-256:
  `2ec8bbb1324f9557d7e2f2e8da10a1728a518194dd5736acdf04e833cc6c13d1`.
  Validation JSONL SHA-256:
  `89fa1dc165565f7ead8236435af528e2a6e3a1bfe7b64d28d849fa42b25c47df`.

## Compared architectures

All arms consume the same sample order, target positions, frozen features,
training budget, and validation IDs.

1. `pooled_ce`: mean-pool the frozen Whisper audio tokens and MiniLM candidate
   tokens, then score each supplied option independently.
2. `shared_crossattn_ce`: each candidate's token states query the same frozen
   temporal audio representation through a trainable shared cross-attention
   readout; train only four-choice cross-entropy.
3. `shared_crossattn_ctc`: the same shared readout and four-choice CE, plus a
   phoneme CTC output from the shared audio projection. CTC has its own
   phoneme-sequence objective. The shared projection receives both gradients.
   CMUdict's `#`, `foreign`, and `french` pronunciation tags are explicit CTC
   symbols; no such labels are dropped.

Two equal-weight inference ensembles were measured without post-hoc
calibration: raw-logit mean of the best `pooled_ce` and `shared_crossattn_ce`
checkpoints; and equal log-probability mean of the `shared_crossattn_ctc`
decision scores and candidate transcript CTC likelihoods.

## Training and validation learning curves

Each arm was initialized separately with seed 17 and trained for exactly 2,048
optimizer updates. Batch size was 32; AdamW learning rate `0.001`, weight decay
`0.0001`, cosine schedule over the full 2,048-update budget; validation every
256 updates. Checkpoint selection used minimum hard-negative validation NLL;
best and final weights are separate. There was no early stopping.

| Step | Pooled train acc | Pooled hard val acc / NLL | Cross-attn train acc | Cross-attn hard val acc / NLL | CTC train acc | CTC decision hard val acc / NLL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 57.03% | 51.73% / 1.0693 | 83.01% | 75.52% / 0.5975 | 75.59% | 70.35% / 0.7004 |
| 512 | 82.03% | 70.61% / 0.7003 | 98.44% | 95.04% / 0.1296 | 95.31% | 86.99% / 0.3314 |
| 768 | 88.09% | 77.12% / 0.5862 | 100.00% | 97.12% / 0.0848 | 98.63% | 90.67% / 0.2677 |
| 1,024 | 95.31% | 79.36% / 0.5251 | 100.00% | 97.33% / 0.0706 | 99.41% | 92.48% / 0.2306 |
| 1,280 | 97.46% | 81.01% / 0.4826 | 100.00% | 97.44% / 0.0647 | 100.00% | 94.08% / **0.2055** |
| 1,536 | 98.44% | 82.03% / 0.4775 | 100.00% | **97.49% / 0.0642** | 100.00% | 94.19% / 0.2064 |
| 1,792 | 98.63% | **82.29% / 0.4705** | 100.00% | 97.49% / 0.0645 | 100.00% | 94.29% / 0.2089 |
| 2,048 | 98.63% | 82.13% / 0.4714 | 100.00% | 97.55% / 0.0645 | 100.00% | 94.29% / 0.2088 |

Train accuracy is a fixed 512-row train subset; `train_recent_ce` is a rolling
training window. Neither is a held-out estimate. All three models' fixed-train
accuracy approached 100%, while pooled validation remained much lower. The
cross-attention CE validation curve improved rapidly and plateaued near step
1,280; its final NLL was slightly worse than its selected checkpoint. The CTC
decision head's best NLL was at 1,280 and did not improve later, despite
continued low train loss. These are overfitting/plateau warnings, not a reason
to discard the separately measured CTC transcript output.

For the auxiliary arm, the training-only initial gradient-ratio rule selected
CTC weight `0.00287614` (maximum allowed `0.2`), making the initial CTC gradient
on the shared audio projection 20% of the CE gradient. The measured shared
projection gradient cosine at the eight validation points was `0.1070,
0.0208, 0.0199, 0.0194, 0.0012, -0.0451, 0.0033, 0.0393` (mean `0.0207`). The
one negative minibatch value suggests occasional conflict; this sparse
diagnostic does not establish absence or prevalence of gradient conflict.

## Selected validation results

Metrics are `Accuracy / NLL / Brier / ECE-15`; all use the same 1,875 hard and
random validation target IDs. Individual checkpoints were selected by hard
validation NLL. ECE uses unmodified softmax probabilities.

| Selected output | Selected step | Hard-negative validation | Random-distractor validation |
| --- | ---: | --- | --- |
| Pooled CE | 1,792 | 82.29% / 0.4705 / 0.2574 / 0.0330 | 83.95% / 0.3957 / 0.2202 / 0.0363 |
| Shared cross-attention CE | 1,536 | 97.49% / 0.0642 / 0.0364 / 0.0107 | 98.29% / 0.0566 / 0.0259 / 0.0087 |
| Shared CTC model's decision head | 1,280 | 94.08% / 0.2055 / 0.1013 / 0.0380 | 95.95% / 0.1364 / 0.0656 / 0.0209 |
| CTC transcript-scoring output | 1,280 | 99.95% / 0.0729 / 0.0089 / 0.0684 | 100.00% / 0.0514 / 0.0061 / 0.0489 |
| Pooled + cross-attention equal-logit ensemble | respective best | 97.60% / 0.0673 / 0.0378 / 0.0053 | 98.08% / 0.0514 / 0.0268 / 0.0059 |
| Cross-attention decision + CTC transcript equal-log-probability ensemble | 1,280 CTC checkpoint | **98.29% / 0.0537 / 0.0278 / 0.0138** | **99.25% / 0.0232 / 0.0110 / 0.0089** |

The cross-attention CE model exceeds pooled CE by 15.20 percentage points on
hard accuracy. The CTC equal-log-probability ensemble exceeds cross-attention
CE by 4.22 points on the same validation predictions. A 10,000-replicate,
seed-17 paired speaker bootstrap over 38 validation speakers gave 95% percentile
intervals of `[+13.02, +17.38]` points for cross-attention CE minus pooled CE,
and `[+3.28, +5.21]` points for the CTC ensemble minus cross-attention CE.
Those intervals are conditional on this exposed, checkpoint-selected
validation set; they are not blind generalization intervals.

The CTC transcript branch alone has poorer ECE than the CE decision output.
The equal log-probability pool improves Accuracy, NLL, and Brier while ECE
remains slightly higher than cross-attention CE. Keep the calibrated
cross-attention CE as a useful alternative; do not choose one output based on
Accuracy alone.

## Runtime, size, and reproducibility

- Local hardware: NVIDIA GeForce RTX 3080 Laptop GPU, 16 GiB. Attempt 02 used
  PyTorch 2.6.0+cu124, Transformers 5.6.2, Python 3.11.9, PyAV 18.1.0,
  NumPy 2.4.6. No packages were upgraded and no cloud or paid compute was used.
- Frozen checkpoints: `openai/whisper-tiny` revision
  `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` (37,760,640 parameters) and
  `sentence-transformers/paraphrase-MiniLM-L3-v2` revision
  `4ca70771034acceecb2e72475f72050fcdde4ddc` (17,389,824 parameters). Frozen
  weight files total 220,631,160 bytes. Both encoders remained frozen.
- Total runtime parameter counts (including frozen encoders): 55,347,329 for
  pooled CE and 55,370,669 for either cross-attention arm. Trainable readout
  parameters: 196,865 and 220,205 respectively. Best checkpoint files are
  789,512 bytes (pooled) and 887,062 / 887,084 bytes (cross-attention CE / CTC).
  Base weights plus one cross-attention checkpoint already exceed the
  provisional 200 MB package target at 221,518,222 bytes, before tokenizer and
  runtime files. No quantization was performed.
- Attempt 02 ran from 2026-12-04 01:59:44 UTC to 02:06:01 UTC (6m17s wall).
  Optimizer time was 56.5s / 115.7s / 139.5s for pooled / cross-attention CE /
  CTC. Eight scheduled evaluations took 17.9s / 23.3s / 44.5s total (2.23s /
  2.91s / 5.56s mean per scheduled evaluation). This is batched validation
  time, not a standalone per-query latency benchmark. Peak PyTorch CUDA
  allocation was 640,008,704 bytes. The largest observed
  process working set was about 7.1 GB. Feature extraction was reused from
  attempt 01 after verifying cache SHA-256
  `86309102a0ffbb8d5710463d1d4149b2a80ff72824da18512f82b46e83e6b7b1`, exact
  dataset/model revisions, and exact feature-key sets. That extraction took
  504.5s for 9,369 audio assets and 4.2s for 10,375 unique option texts; the
  cache is 4,703,583,774 bytes. All new data and outputs are on D: because C:
  had zero free bytes; temporary files were directed to D:. Cloud cost: $0.
- Verification in the sparse experiment worktree: `ruff check .` passed,
  `pytest -q` passed (16 tests present in this worktree), and Python compilation
  of both runners and the changed package modules passed. The generated
  dataset manifest, source hashes, train/validation disjointness, and cache
  provenance were checked before the selected run. GitHub Actions has not yet
  run for the eventual commit.
- Each arm consumed 2,048 updates and 65,328 example occurrences from the same
  7,494 unique training examples (57,834 repeated occurrences, maximum 9
  occurrences per example). Sample-order SHA-256 for every arm:
  `34173b50df21d7e84a02b0b2ef27c39ec240ad0540f098973b6fb1393ca960f8`.
- Every best checkpoint was reloaded and its hard-validation prediction JSONL
  compared exactly against the saved predictions; the runner would fail on any
  mismatch. Final checkpoints are separate and retained. Checkpoint SHA-256s
  and all per-step histories are in the external run report.
- Source tree HEAD at execution was `583853d6bea34f3da424c8b8e7adfcd8e8e84af6`
  plus the local experiment files later committed together. Effective-config
  SHA-256:
  `5fd9814072b10805898dcca060ba5f3a17bc2d6da7cb85bc2d78fb99cf6e9b87`.
- Execution command:

  ```powershell
  $env:PYTHONPATH = 'src'
  $env:PYTHONDONTWRITEBYTECODE = '1'
  $env:TEMP = 'D:\CodexArtifacts\librispeech-multitask-decision-v0\tmp'
  $env:TMP = $env:TEMP
  $env:HF_HOME = 'D:\CodexArtifacts\librispeech-multitask-decision-v0\hf-cache'
  $env:TRANSFORMERS_OFFLINE = '1'
  python scripts/train_librispeech_multitask_decision.py `
    --dataset-dir 'D:\CodexArtifacts\librispeech-multitask-decision-v0\dataset-v1' `
    --corpus-root 'D:\CodexArtifacts\librispeech-train-clean-100-extracted-20261204' `
    --audio-model 'C:\CodexArtifacts\pretrained-reuse-r2\models\audio-whisper-tiny' `
    --text-model 'C:\CodexArtifacts\pretrained-reuse-r2\models\text-minilm-en' `
    --output-dir 'D:\CodexArtifacts\librispeech-multitask-decision-v0\attempt-02' `
    --device cuda --seed 17 --max-steps 2048 --batch-size 32 `
    --eval-interval 256 --learning-rate 0.001 --phoneme-weight 0.2 `
    --frozen-feature-source 'D:\CodexArtifacts\librispeech-multitask-decision-v0\attempt-01'
  ```

- Exact SHA-256s of the experiment source files executed (the run's recorded
  `source_commit` is the base commit above; these working-tree files are
  committed with this report):

  | File | SHA-256 |
  | --- | --- |
  | `configs/pretrained_reuse/librispeech_multitask_audio_v0.yaml` | `ef00e8c695e855c924e411247619302092b8727220f711738c596b89b6d9f6c5` |
  | `scripts/prepare_librispeech_multitask_decision.py` | `1c6d9c766b3bd000e62647b2c7aabe7090e9bb9e86851b53c49fa47f1080d60b` |
  | `scripts/train_librispeech_multitask_decision.py` | `85bc75e91eb8e8c550f59b7648d694ec975586935c06fcb9cdb99ec913ebce89` |
  | `src/tiny_omni_decision/audio_hard_negatives.py` | `3dc67723b7da84554ae4655abae66207df6411b1bd64e4ada403d198848fd721` |
  | `src/tiny_omni_decision/librispeech_splits.py` | `23bf53fa9b54b1016306057f7fd1abc6c72a20ac04528723965a94e78fff3c40` |
  | `src/tiny_omni_decision/multitask_audio.py` | `4edc5d9081052d92e9eb0235a3f85ad0094b980e5d39015517f98e37b9fe2b90` |
  | `tests/test_audio_hard_negatives.py` | `fe602c9e62fd2031938378aec620511326dc774ff11399890f624314823c2f9e` |
  | `tests/test_librispeech_splits.py` | `18756685b411fa0fe33b8df9e1750e5921f952d518d326eaf8534dfe5781ea2d` |
  | `tests/test_multitask_audio.py` | `a2d03aeafd9e1b8ad22d630c819c015c2c9fb28eb96cde5bc5b16f8f52f45b63` |

- Run-report SHA-256:
  `ccfe5b38ac96779fabd64ee86bf1bfc4070e21972428eb77a96038fe54e18670`;
  ensemble-report SHA-256:
  `8b7ff07dca583c8cb777ecae465038df7b519255bac0fe4c90a1936f4f9310db`.
  Selected cross-attention CE checkpoint SHA-256:
  `bf238c00670ccfab5e9249e7c216ab04a04f337120a1297d937962428f607be6`;
  selected CTC checkpoint SHA-256:
  `044500b185e0684500571bed062afb9567220589b3cff47c00dc9a033151294a`.
- External artifacts: `D:\CodexArtifacts\librispeech-multitask-decision-v0\dataset-v1`
  and `D:\CodexArtifacts\librispeech-multitask-decision-v0\attempt-02`.
  `attempt-01` contains the frozen feature cache and the earlier failed run;
  it was not overwritten. Teacher v1, earlier v2 artifacts, other worktrees,
  and PRs were not changed.

## Interpretation and next work

The task-matched readout changes the earlier transfer picture: an existing
Speech Commands readout scored about chance on exposed LibriSpeech dev-clean
transcript choices, whereas this train-clean-100-fitted cross-attention readout
performs strongly on its speaker-disjoint validation. These are different
models, training data, and splits, so this is not a controlled numeric delta.
It is evidence that dataset/task alignment is a major part of this result; it
does not make this score portable to conversational speech, other languages,
image, video, or sensors.

Next, improve and audit data coverage before increasing readout capacity:

1. Retain OOV transcript examples for CE-only training and evaluation, while
   clearly separating rows with valid CTC labels; evaluate whether the current
   38% CMUdict exclusion is avoidable with a pinned alternative lexicon or a
   deterministic grapheme-to-phoneme source.
2. Add a fresh source-disjoint speech-choice evaluation beyond train-clean-100;
   do not retune on this exposed validation or reuse the identity-only audit
   rows as an iterative validation set.
3. Test a predeclared different seed on a newly frozen validation protocol
   before any quality claim is promoted. The current result is one seed.
4. For the broader goal, admit a synchronized audio-video (and eventually
   image/text/sensor) task with labels requiring the paired inputs. This
   experiment has no video, image, sensor, action, feedback-loop, or free-form
   JSON task and does not close the multimodal gate.

No additional run is started by this report. Do not merge this task-specific
readout into a product Teacher based on these validation results alone.
