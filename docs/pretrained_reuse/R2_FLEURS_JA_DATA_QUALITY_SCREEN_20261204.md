# FLEURS Japanese speech-to-text candidate — data-quality screen (2026-12-04)

## Decision

**Promising task shape; do not start fitting yet.** FLEURS offers human-recorded
Japanese speech paired with reviewed transcripts and a natural four-choice
speech-to-text retrieval task. It is materially better aligned with a real
audio Decision than keyword recognition. The current Japanese validation has
only 135 distinct source-sentence IDs, below the roadmap's provisional 200
independent-group floor. The raw records do not expose speaker IDs, so the
publisher's speaker-disjoint split cannot be independently rechecked from the
downloaded metadata. The test split must be considered exposed for this work
because of the handling issue below; do not use it for model selection or claim
it as a blind audit.

This is a source/data audit only: no audio, model, feature cache, or prediction
was loaded; no training, inference, or quality score was produced.

## Pinned source and observed metadata

- Source: [`google/fleurs`](https://huggingface.co/datasets/google/fleurs)
- Hub revision from the public API snapshot: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
- Configuration: `ja_jp`
- Hub card declares `CC-BY-4.0`.
- The FLEURS paper describes manually checked read-speech recordings, a
  speaker-disjoint split, and source-sentence IDs that preserve the parallel
  sentence identity across languages. Its stated domain is read speech, so
  performance would not imply robust conversational audio.
- The official Hub API reports 2,292 train, 266 validation, and 650 test
  examples for `ja_jp` (2,444,785,992 bytes of audio files in total). Only the
  three small Japanese TSV metadata files were fetched to
  `D:\CodexArtifacts\fleurs-metadata-audit-20261204`; audio archives were not
  fetched. SHA-256:
  - train TSV: `728ddfac77544b63692c9b3f39b998b9604822832b2cf733a2620ae1da1aa227`
  - validation TSV: `92beded0999347ad5b8599fe70940e2e7b9232c67c426defb258e596ade94f48`
  - test TSV: `5dd9643511437414681ad3f23508596c621cdf78978724a09f1f06fefe9d300b`

The metadata-only train/validation check found 2,292 utterances over 1,332
sentence IDs in train, and 266 utterances over 135 sentence IDs in validation.
There were zero shared sentence IDs, and the ID ranges were disjoint. Multiple
recordings of the same source sentence are therefore not independent examples;
the sentence ID must be the grouping and bootstrap unit. Speaker identity is
not a field in the TSV. The official test's rows were not included in this
group-overlap calculation.

The paper's retrieval task directly matches the proposed Decision interface:
audio is the query, candidate transcript strings are supplied options, and the
system returns option probabilities. A useful task would need source-sentence
grouped train/validation, distractors matched on length and phonetic/lexical
similarity, option-order controls, text-only/audio-shuffle controls, and
proper-scoring metrics. This remains one read-speech task, not general audio
understanding and not evidence for audio/video fusion.

## Handling note and limitations

The source files are headerless tab-separated records. A first metadata parser
mistakenly treated the first record of each TSV as a header and rendered that
single record in tool output, including one public test transcript. No other
test rows were read by that parser, but conservatively mark the full public test
split as **exposed** for this project. It was not sent to a model, scored, or
used to choose a model. Do not use this split as the sealed audit. The pinned
file hashes are retained above so the screen remains reproducible.

The FLEURS card declares CC-BY-4.0, but a source-level license/attribution
mapping for the reused FLORES-101 text and recording assets has not been made in
this screen. Confirm that mapping and preserve attribution before any product
training or redistribution. No access terms were accepted and no external
account information was submitted.

## Next data gate

Before an experiment, either obtain a predeclared independent validation with
at least 200 sentence groups from a compatible, rights-cleared source, or
explicitly classify any smaller FLEURS pilot as low-power feasibility evidence
and do not use it for a 95% quality claim. Confirm the split speaker guarantee
from source documentation or metadata, freeze the read-speech transcript-choice
task and hard-negative recipe, and keep the public FLEURS test untouched. The
current result is **candidate only**; it does not pass the model-selection or
product-quality gate.

## Reproduction scope

The pinned Hub API/card, FLEURS paper, and FLORES source lineage were checked
without loading media. The metadata files and API counts are stored in the
external artifact directory above. The output displayed during the parser
mistake is deliberately not reproduced here. Official references:

- [FLEURS Hub card](https://huggingface.co/datasets/google/fleurs)
- [FLEURS paper](https://simran-khanuja.github.io/assets/fleurs_slt.pdf)
- [FLORES-101 paper and license statement](https://aclanthology.org/anthology-files/pdf/tacl/2022.tacl-1.30.pdf)
