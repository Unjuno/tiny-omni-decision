# AudioDecisionBench-v0 provenance and data-quality recheck — 2026-12-04

## Disposition

**Use as a task-design reference and a possible future audio-plus-text external
evaluation candidate; do not train on or select a model with the public test
items.** The dataset has a useful decision contract and explicit audio/text
counterfactuals, but this metadata-only recheck cannot certify the minimum
independent-group count, the audio rights of every sample, or label accuracy.
It has no image or video stream, so it cannot qualify the Omni model or the
proposed four-way output-branch design.

No audio payload, answer values, model, or prediction was read. No score was
computed, no access request was sent, and no data was added to a training run.
The separately held-out 8,000 items were not accessed.

## Pinned source and evidence

- Dataset: [`decagon-ai/AudioDecisionBench-v0`](https://huggingface.co/datasets/decagon-ai/AudioDecisionBench-v0)
- Pinned release revision: `18925e0c3f3584ec6ce9dee33e42b7112bf2617e`
- Local metadata-only source snapshot: `C:\CodexArtifacts\pretrained-reuse-r2\audiodecisionbench-source-screen-20261130-attempt-01`
- README SHA-256: `808d2f908d8c2f9b3f1ed747dd20893a48a0d2c89c886b7aab6e39e4a5acd73d`
- Provenance SHA-256: `b58eb7bb4c124d42eb277da8d71e6eab4d2e5d415306501159c48d14fd57e1a1`
- Source-license register SHA-256: `152e4e5d3d6975b75351663860a667ffc1a351cf21ca3180bf1c7e4103cfb5a7`
- Provenance coverage SHA-256: `91942e632858e795975cb6a749fa96bc1f2fe991ac1ba70aa9e5dd9f966d203d`
- Rights screen 06 SHA-256: `3be241278096da0d36fdf659bf839f9f7737996c39b67ea26578fe71397c7897`

The pinned card describes 1,989 public decisions and 8,000 separately held-out
decisions, with audio plus text inputs and choices of 2–78 options. It includes
cases intended to require audio, text, both, or neither because required
evidence is missing. These are useful task categories for a future conditional
readout study. They do not establish that the source labels are uniformly
correct: the provenance distinguishes source-derived labels, deterministic
calculations, constructed examples, and listener-vote distributions, and says
that preserving a trace is not a new human adjudication.

## Data-quality and rights gates found

The publisher's Apache-2.0 notice covers its own questions, menus, contextual
rules, annotations, scoring code, and documentation only where it holds the
rights. Underlying audio, inherited text, and database contents retain their
own source terms. The audio-assets trace closes over 478 metadata records and
reports no missing parent IDs, but creator metadata is present for only 136
records and an upstream locator for 386.

The pinned local license audit used a conservative recorded-term allowlist of
CC0, CC BY 3.0, and CC BY 4.0. Of 1,989 public rows, 1,416 had recorded terms
matching that allowlist before contrast-group closure. After retaining only
complete contrast groups whose recorded terms all match, 1,416 rows remain in
83 groups, with 309 distinct source-evidence IDs. The full public pool has 181
contrast groups; 98 include a non-allowlisted or unresolved term. The
independent-evidence-to-publisher-`component_id` mapping is explicitly
unverified, so the 309 evidence IDs cannot yet be treated as certified
independent bootstrap units. The 83 source-connected components are below the
roadmap's provisional floor of 200 independent groups.

The retained rows are concentrated in RealDESED (927), FLEURS (205), VCTK
(242), and Speech Commands (42). These are decision counts, not unique
recordings or speakers. The audit found 309 distinct evidence IDs and 83
source-connected components after identity closure; publisher `component_id`
correspondence remains unverified.

The local API receipt records `private: true`, while the dataset page is
currently publicly visible. This visibility difference is retained as a
snapshot discrepancy; it does not expand the license grant. Do not mirror the
audio or infer a blanket commercial grant from the repository's Apache label.

## What this means for the model idea

This benchmark supports the *shape* of a useful future task battery: separate
audio-only, context-only, joint, irrelevant-context, missing-evidence,
counterfactual-group, option-order, and abstention cases. If compatible
training data is later admitted, those labels could supervise a shared latent
with small auxiliary task heads while the product output remains calibrated
JSON option probabilities. It does not justify adding heads now: this public
split is an evaluation release, its source-asset terms vary, the group mapping
is incomplete, and it is audio/text only. Cross-attention or a recurrent
world-state update still requires a different, rights-cleared paired
multimodal training source with enough independent groups.

## Reproduction and local checks

The machine-readable summary is
[`audiodecisionbench-source-screen-20261204.json`](../../manifests/pretrained_reuse/audiodecisionbench-source-screen-20261204.json).
It records only revision-level and aggregate counts/hashes, not item IDs or
answer contents. The pinned README, provenance note, release manifest,
coverage report, and rights-audit JSON were SHA-256 checked against the local
snapshot before writing the summary. No source media or model runtime was
used; no CI or fitting run is claimed by this screen.

## Next gate

Do not use the public benchmark for training or checkpoint selection. First
obtain an explicit, complete item-to-component/group mapping and verify the
rights/attribution of every audio parent in any proposed subset. Then choose a
separate rights-cleared training corpus, freeze a source-disjoint calibration
partition, and use this benchmark only for a preregistered, task-scoped
external diagnostic if its group count and sample rights pass the gates.
