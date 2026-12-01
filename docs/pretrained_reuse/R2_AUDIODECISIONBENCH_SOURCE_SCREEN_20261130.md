# AudioDecisionBench-v0 source and data-quality screen — 2026-11-30

## Disposition

**Do not use the release wholesale for product training or full-benchmark
evaluation.** The task design is unusually close to the product contract:
audio plus text, supplied choices, normalized probability output, variable
choice counts, missing-evidence cases, and controls for audio dependence and
option-order sensitivity. But the Hub's Apache-2.0 label applies only to the
publisher's original contribution. The release includes audio and inherited
annotations from 19 source families with mixed CC BY, CC BY-SA, CC BY-NC,
per-recording, database, research-only, and custom terms. A filtered cohort
could be considered only after every contributing audio asset and parent is
matched to an explicit, product-compatible license and every group is kept
whole. No such filtered cohort has been admitted yet.

The public benchmark is already exposed and has answer keys. It is evaluation
only, never training, calibration, checkpoint selection, prompt or threshold
tuning, or repeated comparison. The separate 8,000-item held-out set is not in
the release and was not accessed. For the rights audit, the public decision
*provenance metadata trace* was subsequently read using a strict field allowlist;
its schema contains IDs, provenance, and license metadata, not question text,
options, or target values. No answer-bearing fields were read. No model, audio,
Parquet shard, question, options, target, prediction, or answer key was opened.

## Pinned source and metadata inspected

- Dataset: [`decagon-ai/AudioDecisionBench-v0`](https://huggingface.co/datasets/decagon-ai/AudioDecisionBench-v0/tree/18925e0c3f3584ec6ce9dee33e42b7112bf2617e)
  at revision `18925e0c3f3584ec6ce9dee33e42b7112bf2617e` (2026-11-30).
- Hub API reports public and ungated, with card metadata `apache-2.0`.
- Read-only metadata snapshot: `C:\CodexArtifacts\pretrained-reuse-r2\audiodecisionbench-source-screen-20261130-attempt-01\metadata-receipt.json`, SHA-256 `785cfccd49af276228e148bf7a282a4ff6836701ac27aefdc9de51c4e8d12ec4`.
- Exact revision tree SHA-256: `f361435c1014b3cea1a19bad2a32e786c56b36ef61bba4f6842c80661731a4af`.
- Pinned README SHA-256: `808d2f908d8c2f9b3f1ed747dd20893a48a0d2c89c886b7aab6e39e4a5acd73d`.
- Pinned `PROVENANCE.md` SHA-256: `b58eb7bb4c124d42eb277da8d71e6eab4d2e5d415306501159c48d14fd57e1a1`.
- Pinned `THIRD_PARTY_NOTICES.md` SHA-256: `fcd5e821b408cd85fa7d86966fb8bd8242b51b97dfb67e89c49ad3f7f6136abd`.
- Pinned `source_licenses.json` SHA-256: `152e4e5d3d6975b75351663860a667ffc1a351cf21ca3180bf1c7e4103cfb5a7`.
- Pinned `provenance/coverage.json` SHA-256: `91942e632858e795975cb6a749fa96bc1f2fe991ac1ba70aa9e5dd9f966d203d`.
- Pinned scorer `eval/benchmark_protocol_v13.py` SHA-256: `0b986c4db4eba014ad58c0cfd667ce5cf432ed65794f13ca9454df44ce829208`.

Only small metadata/documentation files and the API/tree listing were fetched;
the eight audio-bearing Parquet shards (281,747,284 bytes total) were not.
The pinned `release_manifest.json` records `private: true`, while the current
Hub API reports `private: false`; the release does not explain this difference.
This is retained as a provenance inconsistency, not silently reconciled.

## Task and label fit

The publisher reports 1,989 public decisions from 443 direct audio assets and
478 assets including parents, across 106 public groups. The full benchmark has
9,989 items; its 8,000 held-out items are not present. The public items cover
32 of 40 task types, use clips of at most 30 seconds, and contain 2–78 choices.
The card describes 701 subjective items scored against listener-answer
distributions, 98 missing-context items, and groups designed to change one
input while holding others fixed. Its official metrics include expected
accuracy for soft labels, group accuracy, Brier score, log loss, task/context
macro-averaging, audio-removal, and option-reversal controls. Confidence
intervals are to resample `component_id`, not item rows.

The publisher's coverage record reports source IDs for 1,989/1,989 decisions,
but original source revisions for 0/1,989. It records a license reference and
parent links for all 478 assets, while original creators are present for only
136/478 and upstream locators for 386/478. A metadata-only audit of the pinned
decision and audio-asset traces found 181 contrast `group_id`s. Of these, 83
groups (1,416 decisions) have recorded annotation and complete audio-parent
license terms that match the CC0/CC-BY allowlist. This is a *recorded-term
screen*, not legal clearance or an admitted dataset: after group closure, only
83/309 assets and parents have creator or track-credit metadata, source
revisions remain absent for all decisions, and upstream URLs are missing for
50/309 assets/parents. Attribution and source-level rights still need review.
The trace calls 242 rows `VCTK`, while the publisher's license table calls the
same-sized source family `VoiceBank`; that nomenclature mapping is unresolved.
It also reports 309 distinct `independent_evidence_id`s in the candidate rows,
but their mapping to the benchmark's 106 `component_id` groups is unverified.
Therefore 309 is not an effective independent sample size, and no confidence
interval or minimum-evidence gate may use it as such. These counts support an
audit trail, but do not establish every asset's rights or independent label
truth.
The publisher distinguishes inherited annotation, deterministic timing
calculation, program oracle, and human-vote supervision; these must not be
treated as interchangeable ground truth.

The benchmark's published Decibel checkpoint was selected using the full
9,989-item benchmark, including held-out results. Its reported overall result
is therefore not an uncontaminated reference ceiling. The public set itself is
already visible and can support at most a precommitted, one-shot development
evaluation with explicit disclosure.

## Rights and data-quality risks

The public rows include source families with terms that block or complicate
product-directed use, including SpokenWOZ (CC BY-NC 4.0), ESC-50 (CC BY-NC 3.0
except a separately identified ESC-10 subset), and TAU 2019 (noncommercial
experimental terms). Dusha uses a custom license; CREMA-D carries ODbL/DbCL
obligations; VocalSound and constructed VocalSound carry share-alike terms;
FMA/OpenMIC and Freesound-derived material require per-recording review. The
fact that the dataset repository is tagged Apache-2.0 is not a blanket grant
for these assets.

FLEURS, VoiceBank and Speech Commands have publisher-level CC BY notices;
RealDESED records CC0 or CC BY per audio file. The metadata-only allowlist
screen retained 1,416 decisions after complete contrast-group closure. This is
still **not an admitted usable subset**: creator/credit and source-revision
gaps remain, the VCTK/VoiceBank name mapping needs resolution, group/component
independence is not established, and task coverage and exact input availability
have not been checked. Do not report a score on these rows as AudioDecisionBench-v0.

## Next gate

Do not fetch audio or answer-bearing data yet. First resolve the rights and
provenance gaps using metadata only: identify creator/credit and original
revision coverage for each retained parent chain; reconcile VCTK/VoiceBank;
map `independent_evidence_id` to the official `component_id`; and independently
verify group-closed source/task counts. The current screen remains
`REVIEW_NOT_ADMITTED`. Only if those checks establish rights, attribution,
benchmark grouping, and enough task-specific evidence should scorer support
for every option count be tested and a one-shot evaluation preregistered. The
public split must never be used for fitting, tuning, calibration, or repeated
comparison. Otherwise reject this source and retain the result as a data-quality
finding.

Machine-readable screen: [`audiodecisionbench-source-screen-20261130.json`](../../manifests/pretrained_reuse/audiodecisionbench-source-screen-20261130.json). Aggregate recorded-term audit (no IDs or answers): [`R2_AUDIODECISIONBENCH_RECORDED_TERMS_20261130.json`](R2_AUDIODECISIONBENCH_RECORDED_TERMS_20261130.json).
