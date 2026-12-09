# LibriSpeech train-other-500 hard-choice data support — 2026-12-09

## Finding

A pinned metadata-only preflight supports **352 four-choice transcript items**
from 352 independently selected train-other-500 chapters. It uses one 4–25-word
target utterance from each chapter and three globally unique hard distractor
transcripts. Each distractor comes from another speaker and chapter, differs
by at most one word, shares at least one word, and has at least 0.65 normalized
character-length ratio. Distractors are ranked with pinned CMUdict phoneme
similarity, vocabulary overlap, and length. The target is excluded from all
distractor pools; no distractor transcript is reused across items.

Of 18,396 utterances in the 359 previously selected source groups, 11,618 were
phonemizable by the pinned CMUdict. All 18,396 normalized transcript strings
were unique. There were 353 eligible target chapters; one target was omitted
because global donor uniqueness left fewer than three hard distractors. The
352 targets cover 352 speakers and chapters, total 2,191.16 seconds (0.609 h),
with a maximum clip duration of 16.3 seconds. The 1,056 selected distractor
transcripts have mean CMU phoneme similarity 0.4171 and mean vocabulary
Jaccard 0.0959 against their targets.

This establishes **label and hard-choice construction support only**. It does
not establish model accuracy, benchmark difficulty, or 95%+ quality. It is a
development evaluation candidate, not a sealed audit. Whisper's exposure to
LibriSpeech is UNKNOWN: the official model card reports aggregate web-collected
training hours without naming component corpora. DistilHuBERT is explicitly
LibriSpeech-ASR-pretrained and must not be presented as an independent-source
test on these examples.

## Data provenance and bounded-media gate

- Original source: [OpenSLR SLR12 LibriSpeech](https://www.openslr.org/12/),
  declared CC BY 4.0. Cite the LibriSpeech source and provide attribution if
  this candidate is later used.
- Metadata mirror: `meetween/mumospee_librispeech` revision
  `8bc197e7c4ec1e080d7055addc67ae715387e271`, whose card states that it is a
  LibriSpeech-derived Parquet conversion and declares CC BY 4.0. Its transcript
  equivalence to the official source archive has not been independently
  checked.
- Metadata Parquet SHA-256:
  `fed5e27a884bd218834e02d4bd646a63f6fe998842203b1429676f6b18abe42a`.
- Source grouping is pinned to `CHAPTERS.TXT` SHA-256
  `2e9db25c250a143b031ca003180acfce84b364e31fbc79250e306303e6f25306` and
  the selected 359-row identity file SHA-256
  `c7ceed9f7214ddd3711abe73f01f9088812f9b1d4fbaae29c699cb3999295371`.
- CMUdict is pinned at
  `cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690`; dictionary
  SHA-256 `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`.

The mirror's audio is stored in one 30,577,558,093-byte Parquet shard with 38
row groups. Footer inspection found no offset or column index on the
`audio.bytes` column. Reading only small `file` columns showed that the 352
target clips fall across all 38 groups; the sum of those compressed audio
column chunks is approximately 30.565 GB. Thus, the mirror does not currently
provide an efficient bounded clip fetch by sample ID. No audio payload was
downloaded. The official OpenSLR archive is approximately 30 GB and publishes
MD5 `d1a0fd59409feb2c614ce4d30c387708`; a streaming selective extraction could
avoid storing the full archive, but would still transfer and decompress the
full archive. That transfer is deferred until a measured inference path and
targeted extraction implementation are ready.

## Reproduction and artifacts

Run `scripts/pretrained_reuse/preflight_librispeech_other500_choice_support.py`
with the pinned metadata, README, CHAPTERS, selected-group, CMUdict, and license
files. Seed 17 is fixed for target selection and option order. CPU tests cover
deterministic one-target-per-chapter selection and unique non-target hard
distractors.

External result directory:
`D:/CodexArtifacts/librispeech-other500-choice-support-20261209-attempt-01/`

- `support-summary.json` SHA-256:
  `ED3A1B930F364B6670DF47F0DD1A80DB5C711A09F3044ADA69B0CCB5A47F50B1`
- `choice-query-ids.json` SHA-256:
  `C54AC4E89FB69D89860B418437B031DA4109A204840BA9206AB93D63EA636ABD`
- Machine receipt:
  [`librispeech-other500-choice-support-20261209.json`](../../manifests/pretrained_reuse/librispeech-other500-choice-support-20261209.json)

No audio, model, GPU, training, calibration, sealed audit, or existing
checkpoint was accessed or changed. No accuracy claim is made. Next, resolve a
bounded and hash-verifiable audio-materialization path; then evaluate the same
frozen Path A checkpoint on paired random and hard distractor conditions.
