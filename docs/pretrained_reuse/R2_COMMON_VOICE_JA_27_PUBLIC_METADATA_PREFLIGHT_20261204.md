# Common Voice Japanese 27.0 public metadata preflight — 2026-12-04

## Disposition

**Promising audio + supplied-transcript Decision lead; not admitted for fitting yet.** It is more useful for the audio branch than the iNaturalist paired species label because it directly pairs speech with a transcript target, and the publisher documents speaker-disjoint train/dev/test partitions. It cannot establish image/video/sensor fusion or the complete Omni objective.

This preflight used only unauthenticated public Mozilla Data Collective catalog and Croissant metadata. It did not create an account, submit email or profile details, accept terms, request access, download any data, inspect clips or labels, or run a model.

## Pinned public record

- Dataset: [Common Voice Scripted Speech 27.0 — Japanese](https://mozilladatacollective.com/datasets/cmu5xbhnf00fmnq07z9p3aa70)
- Dataset ID: `cmu5xbhnf00fmnq07z9p3aa70`
- Slug: `common-voice-scripted-speech-27-0-japane-ea5ad4e9`
- Creator: Mozilla Common Voice
- Catalog publication timestamp: `2026-09-17T19:29:34.491Z`
- License declared in the catalog and Croissant record: CC0-1.0
- Task/locale/format: ASR / Japanese (`ja`) / MP3
- Archive: `common-voice-scripted-speech-27-0-japane-ea5ad4e9.tar.gz`
- Reported archive size: 15,417,014,005 bytes (about 14.36 GiB)
- Publisher checksum string: `dba2e11b7b1365360a5f1f31a97cd83410760b9071734c0376d896428c299882`. The public catalog API does not specify the checksum algorithm; this is **not** independently verified against an archive.
- The public Croissant record identifies version `1.0`; this differs from the human-facing Common Voice release name `27.0` and is retained as-is.

Machine-readable receipt and exact response hashes: [`common-voice-ja-v27-public-metadata-preflight-20261204.json`](../../manifests/pretrained_reuse/common-voice-ja-v27-public-metadata-preflight-20261204.json). Raw public API responses are retained outside Git under `D:\CodexArtifacts\common-voice-ja-v27-public-metadata-preflight-20261204-attempt02`.

## Data-quality evidence and limits

The official Common Voice documentation says each entry pairs a unique MP3 clip with a TSV metadata row, and that `validated` clips have at least two votes with more accepts than rejects. It describes train/dev/test as subsets of validated clips split so no speaker appears in more than one subset. The same documentation prohibits attempts to identify speakers.

The current public Japanese catalog/Croissant response gives no train/dev/test row totals, pseudonymous speaker-group totals, transcript vote counts, source-sentence IDs, or per-class task support. Those must be measured from the exact archive after legitimate access. For the Decision task, keep every transcript and difficult item; create hard negatives without allowing the same normalized source sentence or speaker group to straddle train and development. Use the official test only once after task, model and selection rules are frozen.

The platform requires a complete profile and agreement to dataset terms before download. Those steps were not performed. Common Voice is available exclusively through Mozilla Data Collective; do not use a third-party mirror. See [Common Voice dataset documentation](https://common-voice.github.io/common-voice-docs/en/datasets/), [MDC API access requirements](https://mozilladatacollective.com/api-reference/docs), and [MDC terms/download FAQ](https://community.mozilladatacollective.com/faq-what-is-the-mdc-public-api/).

## Admission gates

1. Acquire the exact public archive only through the official MDC flow after access is legitimately available; verify its reported checksum and preserve the exact receipt.
2. Record train/dev/test counts and hash the manifests. Verify speaker disjointness using only publisher-provided pseudonymous grouping fields; never attempt speaker re-identification.
3. Measure source-sentence, normalized-text, clip-hash, and project-history overlap before freezing a new train/development split. Keep the official test closed.
4. Audit accepted transcript quality on a preregistered, blinded sample and preserve ambiguous/disputed items for separate reporting rather than silently removing them.
5. Only then create a task-specific audio-to-transcript-choice Path A run with hard phonetic/lexical/length distractors, text-only and audio-shuffle controls, option-order controls, group bootstrap intervals, and Accuracy/NLL/Brier/ECE.

Passing these gates would establish an audio + text task, not the required image/video/sensor or synchronized joint-modality quality. No fitting or product claim is authorized by this metadata preflight.
