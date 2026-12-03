# LibriSpeech exact-length Path A fit — 2026-12-03

## Run contract

This is one seed-17 frozen-feature Path A fit on the separately versioned
`exact_wordcount_hard` condition. Whisper Tiny and MiniLM features were reused;
only the 344,321-parameter candidate scorer was trained. Training used 13,902
unique audio assets (13,877 exact-word-count rows and 25 explicitly flagged
legacy-hard fallbacks). Validation used 3,467 unique audio assets (3,444 exact
and 23 flagged fallbacks). No validation rows were used for fitting gradients.

The selector was minimum validation group NLL on the exact-word-count condition
only, using the existing Path A settings: AdamW, learning rate 0.001, weight
decay 0.0001, Brier loss weight 0.2, maximum 40 epochs, patience 8, and
min-delta 0.0001. The selected checkpoint is a new artifact; no existing
checkpoint or feature cache was modified. This run is development-only because
the frozen validation set selects the checkpoint. Sealed audit was not opened.

## Learning curve and stopping

| Epoch | Train CE | Validation NLL (exact condition) | Cumulative optimizer updates |
|---:|---:|---:|---:|
| 1 | 1.2894 | 1.1731 | 218 |
| 4 | 0.4405 | 0.5227 | 872 |
| 7 | 0.1670 | 0.4177 | 1,526 |
| 10 | 0.0695 | 0.4056 | 2,180 |
| 14 (selected) | 0.0154 | **0.3797** | 3,052 |
| 18 | 0.0067 | 0.4067 | 3,924 |
| 22 (stop) | 0.0032 | 0.4249 | 4,796 |

The run stopped at epoch 22 after eight evaluations without a new best. Train CE
continued falling while validation NLL worsened after epoch 14, an overfitting
signal. The full run consumed 305,844 condition-row exposures. The selected
checkpoint had seen 194,628 condition-row exposures. These are repeated
presentations of 13,902 unique train utterances, not unique examples. The
selected checkpoint was reloaded and its predictions matched the saved best
logits.

## Validation metrics

| Condition | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---:|---:|---:|---:|---:|
| Random distractors | 92.62% | 0.2214 | 0.1134 | 0.0275 | 0.9528 |
| Existing hard distractors | 91.06% | 0.2528 | 0.1348 | 0.0291 | 0.9361 |
| Exact-word-count hard | **87.54%** | **0.3797** | **0.1952** | **0.0477** | 0.9138 |

For context, the prior fixed checkpoint scored 87.40% / 0.3775 NLL / 0.1866
Brier / 0.0507 ECE on the same exposed exact-length validation condition.
The new fit changes Accuracy by +0.14 percentage points, worsens NLL by
0.0022 and Brier by 0.0085, and improves ECE by 0.0030. The old checkpoint's
selection provenance is UNKNOWN, and the new checkpoint was selected on this
validation set; these values do not establish a reliable model improvement.

The exact condition remains difficult after task-matched fitting. That result
does not prove model-family capacity limits or general audio limitations: this
is one narrow read-audiobook task, one seed, one exposed validation split, and
one frozen feature pair. The 25/23 fallback rows remain in all reported counts.
Because distractor transcripts are reused (up to 39 times in train and 28 in
validation), estimates may be correlated beyond the speaker grouping; no
donor-connected-component confidence interval is claimed.

## Artifacts and reproduction

- Run report: `D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-exact-length-patha-20261203-attempt-01\run-report.json`
- Run report SHA-256: `F414FFFF78B6877EF481AEDA600247551839576E6068A9F5ED01BFFF747A43FC`
- Selected checkpoint: `exact-length-joint-best.pt`; SHA-256 `24EC19CB7E590D5C0243B1E4885C663356401F0BBF73CA6F0487CACE348E5F77`
- Validation predictions SHA-256: `A3FA212FB8CF63A211CB0B258090D1062837C79BE987937831789E3D0E046068`
- Source commit: `3f200348fa782684c30d57c7de0def9127ea8046`
- Fitter source SHA-256 at execution: `D70CCA93828356F89E55542663988A8FCCD73D0FF08D5C6E41AE64B2BAC3745E`
- Runtime: Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2, NumPy 2.4.6; CPU only; 26.2 s fitting, 30.9 s elapsed; cloud cost $0.

The committed fitter is
`scripts/pretrained_reuse/fit_librispeech_exact_length_patha.py`. Run it with
the pinned train/validation JSONL and existing train-audio,
validation-audio, and text feature caches. It rejects a reused output directory
and verifies the frozen JSONL hashes before creating artifacts.

## Decision

Keep the exact-length condition as a separate, harder data control. Do not
replace the old task or claim a performance gain. The near-zero train CE and
validation-NLL rebound show why data construction and validation curves must
be considered before adding capacity or more output branches. Further use of
this exposed validation is limited to development diagnostics; any clean
quality claim needs a new untouched, source-grouped audit set.
