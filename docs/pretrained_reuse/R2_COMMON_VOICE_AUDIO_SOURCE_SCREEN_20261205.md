# Common Voice audio source screen — 2026-12-05

## Decision

`CANDIDATE_NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`.

Common Voice is a plausible source for a narrowly scoped audio Decision task:
select the spoken transcript from supplied alternatives. The official release
uses crowd validation, exposes pseudonymous speaker grouping, and provides
speaker-disjoint train/dev/test partitions. Those properties make it a stronger
data-quality lead than an audio corpus with only one recordist or no group key.
This screen does not establish that a small Decision model can solve the task,
that the prompt is uninformative, or that the transcripts are error-free.

The English spontaneous release has clean transcription supervision and a
manageable archive size, but only 78 dev and 62 test pseudonymous users. It is
below the repository's provisional 200-group screen for a stable quality
evaluation. The English scripted release has much greater scale, but its
94,956,262,763-byte release exceeds current local free space and the public
aggregate statistics do not report speaker counts per split. No data use or
model fit is justified until the exact candidate split, group support, prompt
overlap, rights/terms, and local storage gates are resolved.

## Pinned public metadata and rights

- Official `common-voice/cv-dataset` repository `main` was pinned at
  `65ca2460d5e686ea03902a932bbca09b322dc4b0` on 2026-12-05.
- Scripted Speech v27.0 metadata file:
  `datasets/scripted-speech/cv-corpus-27.0-2026-09-11.json`; SHA-256
  `6f1b7a28b299a263efaf73787569e50cfbda0fa1ccda2eeb52ecf3a046aaf867`.
- Spontaneous Speech v5.0 metadata file:
  `datasets/spontaneous-speech/sps-corpus-5.0-2026-09-11.json`; SHA-256
  `5d5c8437fd79e05211dfbbc273344627e10d1ae8ea9accece16fcbb98d9e0cbe`.
- Mozilla's current dataset documentation states language datasets are
  CC0-1.0 unless the dataset page says otherwise, and the Common Voice terms
  prohibit attempting to determine speaker identities. Any later use must
  preserve that restriction and verify the exact dataset-specific terms before
  downloading.
- Current Mozilla documentation says releases are available through Mozilla
  Data Collective (MDC). No account action, terms acceptance, or data access
  was performed.

## Public aggregate evidence

| Release | English support from official metadata | Label evidence | Feasibility / main limitation |
|---|---|---|---|
| Scripted Speech v27.0 (`en`) | 2,591,456 clips listed; 1,147,829 train, 16,403 dev, 16,403 test; 100,546 total users. 1,929,854 clips are in the validated bucket; 2,826.8 validated hours. | Community validation; the official repository documents `client_id` as a hashed user UUID and says its corpus builder maximizes speaker diversity. It does not publish per-split user counts in this aggregate file. | Metadata declares 94,956,262,763 bytes (94.96 GB decimal; 88.43 GiB). At the snapshot, C: had 4.64 GB free and D: 69.75 GB. Do not download. Train/dev/test counts do not exhaust the validated bucket. |
| Spontaneous Speech v5.0 (`en`) | 5,898 total clips / 18.6 h; 2,474 validated transcripts / 8.39 h. Train: 1,569 clips / 266 users; dev: 548 / 78; test: 357 / 62. | The publisher says audio is transcribed and reviewed; 2,474 of 2,571 transcriptions are validated and 97 remain pending. 342 transcriptions (13.3%) were edited during validation. | MDC lists 519.05 MB. Dev/test user counts are below the provisional 200-group screen, and user counts are publisher aggregates, not independently verified natural-person counts. |

The counts above are source metadata, not model examples already inspected or
quality results. The v5 spontaneous release includes 327 validated prompts,
51 invalidated prompts, and 159 unresolved prompts; a later task must audit
prompt-only predictability and repeated prompt/content overlap before training
or evaluation. Its normal split is documented as speaker-disjoint, but this
screen has not independently verified clip-level membership or the split.

## Data-quality disposition

1. **Spontaneous English is the better near-term quality lead**, because it
   reflects unscripted responses and has reviewed transcripts; however, its
   small dev/test speaker pools make it exploratory rather than a strong
   product-quality selection set.
2. **Scripted English is not a shortcut around data scarcity.** It is much
   larger, but source size, missing per-split group counts, possible repeated
   sentence overlap, and current storage prevent admission from this metadata
   screen alone.
3. A future transcript-choice protocol must freeze hard distractors and option
   order before any evaluation, keep all clips from a pseudonymous user in one
   partition, audit normalized sentence/prompt overlap, and compare audio-only
   against prompt-only and text-option controls. Keep MDC's no-speaker-
   identification term intact.
4. Do not open the public test partition during source selection or iterative
   development. If later admitted, reserve it for a single final evaluation
   after configuration and selection rules are frozen.

## Scope and reproduction evidence

Only official repository metadata JSON, the official dataset documentation,
and public MDC catalog metadata were read. The two JSON files were stored
outside the repository at
`D:\CodexArtifacts\pretrained-reuse-r2-local\common-voice-sps-v5-source-screen-20261205-attempt-01\`.
No audio, TSV rows, prompts, validation/test labels, public test payload, model,
feature cache, GPU, or sealed audit was accessed. No MDC agreement was accepted,
no dataset was downloaded, and no training or evaluation was performed.

Primary sources:

- [Pinned Common Voice metadata repository](https://github.com/common-voice/cv-dataset/tree/65ca2460d5e686ea03902a932bbca09b322dc4b0)
- [Official Scripted Speech schema and split notes](https://raw.githubusercontent.com/common-voice/cv-dataset/65ca2460d5e686ea03902a932bbca09b322dc4b0/datasets/scripted-speech/README.md)
- [Official Spontaneous Speech schema and quality pipeline](https://raw.githubusercontent.com/common-voice/cv-dataset/65ca2460d5e686ea03902a932bbca09b322dc4b0/datasets/spontaneous-speech/README.md)
- [Mozilla Common Voice data rights](https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/)
- [Mozilla current dataset access and terms](https://common-voice.github.io/common-voice-docs/en/datasets/)
- [MDC English Spontaneous Speech catalog entry point](https://mozilladatacollective.com/datasets?q=Common+Voice+Spontaneous+Speech)

The machine-readable receipt records exact source revisions, metadata hashes,
reported split counts, storage snapshot, and access boundaries.
