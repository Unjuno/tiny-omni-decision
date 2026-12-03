# Fluent Speech Commands source screen — 2026-12-04

## Source and task fit

The publisher's [dataset page](https://fluent.ai/fluent-speech-commands-a-dataset-for-spoken-language-understanding-research/) describes 30,043 spoken smart-home commands from 97 speakers, with action/object/location slots and 31 intents. It publishes speaker-disjoint train/validation/test splits of 77/10/10 speakers. The task is relevant to audio-native intent decisions and the supplied options could be built from intent labels without treating unobserved labels as negatives. However, only 10 speakers are in each held-out split, limiting evidence for broad speaker generalization.

## Decision

**Not admitted for product-directed use.** The publisher states that the dataset is for academic research only and is licensed CC BY-NC-ND 4.0. That restriction is incompatible with the repository's product-directed data gate. No dataset archive, clips, transcripts, or test examples were accessed; no account terms were accepted and no data were downloaded.

## Reproduction

- Publisher: Fluent.ai
- Official page: `https://fluent.ai/fluent-speech-commands-a-dataset-for-spoken-language-understanding-research/`
- Page publication date: 2020-04-03
- Archive revision/hash: not inspected because the use-rights gate already fails
- Repository inventory search: no prior Fluent Speech Commands-specific screen found
- Status: `NOT_ADMITTED_PRODUCT_DIRECTED_USE`
- Payload/model/GPU/evaluation access: none

The machine-readable screen receipt is [`fluent-speech-commands-source-screen-20261204.json`](../../manifests/pretrained_reuse/fluent-speech-commands-source-screen-20261204.json).
