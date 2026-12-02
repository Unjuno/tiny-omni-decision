# Common Voice Spontaneous Speech English 5.0 access recheck — 2026-12-03

## Disposition

`PROMISING_AUDIO_TASK; ACCESS_TERMS_ACCEPTANCE_PENDING; NO_PAYLOAD_ACCESSED`.

This is a plausible, narrow source for transcript-choice decisions over
spontaneous English responses. It is a stronger label/task match for natural
speech than the fixed-vocabulary Speech Commands task, but it cannot support
general audio or multimodal quality by itself. The official listing is CC0;
Mozilla also prohibits speaker re-identification and re-hosting. The Data
Collective API requires authentication and says users must complete profile,
terms, and any access requirements in the web UI before requesting a download.
Those user-specific terms have not been accepted here. No dataset archive,
individual audio files, official split artifacts, or publisher-test partition
was accessed. The public card's aggregate statistics and displayed sample
response snippets were visible; they were not used for evaluation or fitting.
No authenticated download endpoint was called.

## Pinned public source facts

- Dataset: Common Voice Spontaneous Speech 5.0 — English (`en`), MDC ID
  `cmu5nqn1h00vwmi07b4dbk085`; version `sps-corpus-5.0-2026-09-11`.
- Current official card: CC0-1.0; 519.05 MB; 5,898 clips / 642 speakers,
  including 2,474 validated transcripts from 8.39 hours. It reports 342 edited
  transcriptions (13.3%).
- Publisher partitions among validated rows: train 1,569 clips / 266 speakers;
  dev 548 / 78; test 357 / 62. Common Voice documents that speakers do not
  appear in more than one split. Do not inspect or use publisher test.
- The pinned publisher statistics source is
  `common-voice/cv-dataset@65ca2460d5e686ea03902a932bbca09b322dc4b0`,
  `datasets/spontaneous-speech/sps-corpus-5.0-2026-09-11.json`.
- Train + dev provide 2,117 validated examples from 344 speaker groups. This
  clears the 200-group source-screen floor in aggregate, but a five-fold
  partition would yield only about 69 validation speakers per fold. A
  single predeclared 70/30 speaker-group split would yield roughly 103
  validation speakers and remains a low-power, task-specific diagnostic.
  The exact usable counts, prompt coverage, edited-label rate, normalized
  transcript duplicates, and class/task support cannot be established until
  the authorized archive and metadata are available.

## Candidate task and data safeguards

Candidate task: given a spontaneous audio response and four transcript
candidates, select the validated source transcript. This tests audio-conditioned
transcript discrimination; it is not semantic QA or general speech reasoning.
Distractors should be frozen using other responses to the same prompt, with
length matching and deterministic construction. Required controls include
text-only and prompt-only scoring, candidate-position balance, group-disjoint
speaker splits, normalized-text overlap checks, and per-speaker metrics. Use
only validated train/dev rows; keep reviewed rows out of fitting if selected
for a separate human-audit subset. Do not infer missing transcripts or use
publisher test to fill an undersized split.

## Access gate

The official dataset page and rights documentation list CC0 but prohibit
speaker identification and re-hosting. The download API documents a required
profile and terms agreement completed in the web UI. No terms have been
accepted on the user's behalf. Proceed only after the account owner completes
the official access step and places the exact archive locally; then pin archive
hash and audit metadata/split integrity before deciding whether the candidate
clears the task-quality gate.

## Source references

- [Official dataset card and statistics](https://mozilladatacollective.com/datasets/cmu5nqn1h00vwmi07b4dbk085)
- [Common Voice datasets and speaker-disjoint partition rules](https://common-voice.github.io/common-voice-docs/en/datasets/)
- [Common Voice CC0 and privacy rules](https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/)
- [Data Collective download endpoint prerequisites](https://mozilladatacollective.com/api-reference/docs)
- [Existing source preflight](R2_COMMON_VOICE_SPONTANEOUS_EN_SOURCE_PREFLIGHT_20261201.md)
