# Common Voice Spontaneous Speech English v5.0 source preflight — 2026-12-01

## Disposition

`CANDIDATE_REVIEW_PENDING_ARCHIVE_AUDIT`. This is a plausible source for a
narrow audio Decision task: choose which of four supplied transcripts matches
a spontaneous spoken response. It is not a general audio-reasoning benchmark,
and cannot establish multimodal quality by itself. No dataset archive, clips,
transcriptions, questions, or test examples were downloaded or opened during
this source screen.

The public record lists CC0-1.0, while the dataset and Common Voice docs also
prohibit speaker re-identification and re-hosting. Keep the data local, do not
attempt to identify speakers, and do not commit/share audio or transcript
content. The Data Collective's published API says downloading requires an
account and acceptance of terms through its web UI; I did not sign in, accept
terms, or request a download.

## Pinned public metadata

- Dataset: Common Voice Spontaneous Speech 5.0 — English (`en`), MDC ID
  `cmu5nqn1h00vwmi07b4dbk085`.
- Dataset card release date: 2026-09-17. Corpus cut-off/version:
  `sps-corpus-5.0-2026-09-11`.
- Dataset card reports 519.05 MB; the versioned public statistics report
  544,267,165 bytes and checksum string
  `390b5a54c9afe0cc01da039ad206248f85682f247dd2b27d4cc0ab9a68e860b6`.
  The statistics file does not identify that checksum algorithm, so it is
  recorded as publisher-provided without calling it SHA-256.
- Statistics source is pinned to `common-voice/cv-dataset` commit
  `65ca2460d5e686ea03902a932bbca09b322dc4b0`, file
  `datasets/spontaneous-speech/sps-corpus-5.0-2026-09-11.json`.
- English: 5,898 audio clips, 642 users, 2,474 validated transcripts, 18.6
  total hours / 8.39 validated hours; 342 transcripts are marked edited.
- Official partition: train 1,569 clips / 266 users / 4.96 hours; dev 548 / 78
  / 1.84 hours; test 357 / 62 / 1.58 hours. Official Common Voice docs say
  these partitions are speaker-disjoint. Train + dev therefore supply 2,117
  validated rows and 344 anonymous speaker groups by the publisher's counts;
  test remains untouched.
- The card describes spontaneous responses to questions, and lists metadata
  fields including a hashed `client_id`, `audio_id`, `prompt_id`, prompt,
  transcription, vote count, split, and quality flags. These fields make
  source-grouped checks possible without attempting to resolve anyone's
  identity.

## Data/task assessment

This is preferable to a tiny fixed-vocabulary speech task for a language
condition-following benchmark because clips contain natural responses, a
prompt, and a transcript. For a tightly-scoped first experiment, the audio is
the query and the four options are transcript candidates; the decision target
is the source transcript. Distractors should be selected deterministically
from other responses to the same prompt and matched on length, without using
audio embeddings or model scores. This creates phonetic/lexical hard choices
while the correct option remains mechanically known from the reviewed
transcription. A text-only option baseline is mandatory to detect option-set
artifacts. Do not call this semantic QA or general decision ability.

Before admission or fitting, audit the downloaded metadata and assets for:

1. Actual unique `client_id` counts per split and verify zero split overlap;
   use IDs only for grouping and discard them after deriving stable group
   hashes.
2. Exact normalized transcription overlap across train/dev/test. Keep repeated
   normalized content in one partition or exclude ambiguous repeats; never
   expose the test partition during iterative work.
3. Missing files, invalidated/reported recordings, short/long audio, edited
   transcription rates, prompt support, and the number of complete same-prompt
   four-choice groups.
4. Distractor difficulty, answer-position balance, transcript-length and
   prompt-only baselines, and the effective number of unique speakers,
   prompts, and normalized answers after filtering.
5. Frozen task manifest, source archive hash, exact split/sample-ID hashes,
   and an output path outside Git. Do not redistribute the Common Voice
   archive or media.

The publisher's dev partition has only 78 users and test 62. These are too few
for strong claims under a 100-group-per-evaluation-fold planning floor. If the
metadata audit confirms usable train/dev counts, use grouped folds over only
the train+dev publisher partitions for model development, keep publisher test
sealed, and report the limited group support. If exact-content de-duplication
causes a sharp reduction, reject the candidate rather than changing group
rules or borrowing test rows.

## Required access step

The source and task appear compatible with local research/model training under
the published CC0 terms, subject to the stated no-identification and
no-rehosting constraints. The remaining access step is to satisfy the Data
Collective's account/terms requirement through its web interface. Do not use
the API to bypass that gate. After the account owner accepts the terms and
places the archive in a local path, the metadata-only admission audit can run
without opening the sealed publisher test content.

## Sources

- [Official English dataset card](https://mozilladatacollective.com/datasets/cmu5nqn1h00vwmi07b4dbk085)
- [Pinned publisher statistics file](https://github.com/common-voice/cv-dataset/blob/65ca2460d5e686ea03902a932bbca09b322dc4b0/datasets/spontaneous-speech/sps-corpus-5.0-2026-09-11.json)
- [Common Voice dataset access, split, and privacy requirements](https://common-voice.github.io/common-voice-docs/en/datasets/)
- [Common Voice data rights](https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/)
- [MDC API access requirements](https://mozilladatacollective.com/api-reference/docs)
