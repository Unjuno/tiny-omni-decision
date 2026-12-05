# LibriSpeech train-clean-360 data integrity audit — 2026-12-05

## Scope and safety

This is a read-only audit of the already-used train-clean-360 Path A transcript-choice corpus and the exact validation rows saved by its prior run. It checks corpus construction and shortcut/dependence risks because data quality can limit or inflate a measured model result. It did not train, load or evaluate a model; read audio payloads, checkpoints, sealed-audit data or prediction scores; or use the GPU. Saved prediction files were read only for sample IDs and target option indices so the exact validation subset could be reconstructed.

The prior run and dataset remain unchanged. Audit outputs are outside the repository under `D:\CodexArtifacts\librispeech-train360-data-quality-audit-20261205-attempt-01` through `attempt-06`; each attempt is preserved. Attempt 04 adds candidate-text overlap checks; attempt 05 adds direct source-ID overlap checks; attempt 06 also reports source-ID coverage separately by split.

## Frozen inputs and reproduction

The dataset, training report, effective config, prediction-ID files, and source result manifest match the hashes in the earlier train360 report and audit JSON. The exact train/validation JSONL SHA-256 values are:

| Input | SHA-256 |
| --- | --- |
| Train JSONL | `e6b60a9e690d04b6764d5a370cd1aeb26cb4abf5943b806e59b676f8875c8ace` |
| Validation JSONL | `e68bad11b70ec3f0f07ac982abfa3f4bf817730e4af076b4d77d373b8a7505f5` |
| Dataset manifest | `98c24bb38a9c60f0a16642d28101a2cd91b6dc9f804c0da86330e8f4faf9f59e` |

The audit reconstructs the exact 3,899 validation rows used by the saved run from matching hard/random prediction IDs and target indices, without reading their scores. The full validation JSONL has 4,066 rows; 167 were not consumed after the recorded input-length filter.

```powershell
python scripts/audit_librispeech_train360_data_integrity.py `
  --dataset-dir D:\CodexArtifacts\librispeech-multitask-decision-train360-20261204-attempt-01\dataset-v1 `
  --training-dir D:\CodexArtifacts\librispeech-multitask-decision-train360-20261204-attempt-01\training `
  --output D:\CodexArtifacts\librispeech-train360-data-quality-audit-20261205-attempt-03\audit.json
```

Attempt 04 audit JSON SHA-256: `ea1c222eb5e97c593c941a9d91fe9fceb41c21bcc05094153ea703e9aad0a13f`. Attempt 06 audit JSON SHA-256: `5556fe9b6a950ab29cfc1081e5aace5e4bc9c1ba18803378ee8333990173eab4`. The script stores source training-code commit `66092569554b3b045e2e3afd0446e5e4e2c33cd7`; its attempt-06 SHA-256 is `a7f95d7c9f59a9415ce03a7962847b2332ce042ef36b3a88d0a9e1211a5d2904`.

## Findings

### Split and label-position checks

The frozen train split has 16,287 rows and the raw validation split 4,066. Cross-split overlap counts are zero for sample ID, speaker ID, normalized target transcript, and target audio SHA-256. In the exact 3,899-row evaluated subset, every target transcript and target audio asset is unique; it spans 138 speakers and 305 chapters.

Target positions are close to balanced, so a fixed option-position shortcut does not explain the prior result. Train counts by target position are `[4093, 4067, 4059, 4068]`. Counts for the exact evaluated subset are `[975, 947, 965, 1012]`; its majority-position baseline is 25.96%.

The follow-up compared every normalized train and validation option text for both hard and random conditions. There are zero shared option texts across the splits. There are also zero train distractor mentions matching a validation target transcript and zero validation distractor mentions matching a train target transcript. This closes the checked lexical candidate-overlap concern for these frozen JSONL files; it does not establish perceptual, phonetic, semantic, or source-level independence beyond the speaker, target transcript, and audio-hash gates above.

The direct source-ID audit reports `incomplete_or_unavailable` for both conditions: 0 of 16,287 train rows and 0 of 4,066 raw validation rows has the new `choice_sample_ids_by_condition` field. Therefore the zero lexical cross-split overlap is established, but source-identity overlap for distractors in this historical dataset remains unknown. The new generator field enables this gate for future output; it cannot retroactively repair this corpus.

### Candidate-text reuse and answerability shortcuts

Repeated option text is substantial in both conditions. Among hard-negative rows, 3,495 of 4,018 distinct normalized option texts occur in more than one row; one text occurs in 18 rows. Among random-negative rows, 3,806 of 4,048 distinct texts repeat; one occurs in 11 rows. Connecting validation rows that share a speaker or any candidate text yields one 3,899-row component in each condition. This component is a conservative dependence warning, not a claim that all rows are statistically dependent in the same way.

The hard-negative set has measurable length cues: a closest-to-median word-count heuristic has 32.21% expected accuracy (ties receive fractional credit), and a longest-character-count heuristic has 28.98%. In the random-negative set those heuristics are near chance (25.22% and 25.13%). These simple checks show that the two distractor conditions differ in answerability cues; they do not establish that length explains the model's high score.

The dataset JSONL does not preserve distractor source IDs. A conservative reconstruction maps a distractor only when its normalized text matches the unique target transcript of another row in the same split. In the exact hard validation set, 11,354 of 11,697 distractor mentions map to 3,417 such target sample IDs; 2,669 mapped donor IDs are reused across rows, with a maximum of 17 rows per donor. The other 343 mentions (119 distinct texts) lack a checked donor identity. In random validation, 11,268/11,697 mentions map to 3,688 target IDs; 3,049 donors are reused, maximum 10; 429 mentions (149 texts) remain unmapped. This reconstruction is partial: it cannot identify candidate sources that are absent from the split or recover original selection provenance.

### Provenance fix for future corpus generation

The LibriSpeech preparation script now writes `choice_sample_ids_by_condition` alongside each option list. IDs use the same post-shuffle order as the choices, including the target's own source ID at `target_index`. A focused synthetic test verifies the ID/text alignment for both conditions. This change affects only future runs of the preparation script; it did not rewrite or rehash the frozen train360 corpus or prior outputs. The existing train360 rows still lack direct distractor provenance, so their donor counts above remain reconstructed and incomplete.

## Interpretation and data-quality decision

The train/validation target and media split gates pass for the checked identity fields, and option-position balance rules out a trivial fixed-slot explanation. However, repeated distractor candidates create broad cross-row reuse, and the saved row format omits donor identities. The prior 99.82% hard-negative validation accuracy remains a valid description of that exposed, selected validation run, but its speaker-only bootstrap may understate uncertainty because it does not model all shared-candidate reuse. The text-reuse graph is too connected to support a useful independent-cluster bootstrap from this already-exposed validation set.

Do not tune or re-evaluate against this validation set to resolve the issue. For a new data-quality claim, preserve distractor source IDs and generation provenance, assign examples by source identity before constructing choices, and evaluate on a fresh speaker- and candidate-source-disjoint cohort. Keep transcript-choice accuracy task-specific; this audit provides no evidence for broad audio, multimodal, or product quality.

## Validation

The audit and future-provenance code are covered by `tests/test_audit_librispeech_train360_data_integrity.py`. On 2026-12-05, the focused suite passed (11 tests), the full CPU-forced repository suite passed (2,981 passed, 11 skipped), and `ruff check .` passed. A simulated missing-PyAV import check passed after moving the optional PyAV import into the audio-inspection function. GitHub Actions run `47501853724` passed for commit `1ef93c5272d660d638d7309842eee9bb96284a8a`; the preceding `f3f1f98c` run failed the test job because PyAV was imported eagerly even though CI installs only the dev extra. The follow-up moved that import into the audio-inspection function. Later source-ID audit changes are not covered by that CI result until their own head completes CI. No changes were made to the frozen corpus, original run, checkpoints, legacy worktrees, or sealed audit.
