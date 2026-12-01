# AudioDecisionBench source-group identity audit — 2026-12-01

## Finding

The pinned public provenance trace is useful for auditing rights and media
identity, but its 181 `group_id` contrast groups are not all independent
source units. Across the complete public subset, eight `recording_group_id`
values occur in multiple contrast groups, linking 16 groups into 171
source-identity connected components. The largest connected component joins
four contrast groups. Asset IDs, byte SHA-256, PCM SHA-256, and recorded
original-recording IDs do not repeat across contrast groups in this trace.

The recorded-term allowlist cohort contains 83 complete contrast groups and
1,416 decisions. After closing over asset parents and source identities, it
still has only 83 source-identity components. There are no recorded-group
identity collisions between those 83 groups. This is an identity-count audit,
not a license clearance, label audit, model evaluation, or permission to use
the already exposed public benchmark as training data.

## Method and data boundary

The audit used only the SHA-verified provenance-only metadata snapshot for
`decagon-ai/AudioDecisionBench-v0` revision
`18925e0c3f3584ec6ce9dee33e42b7112bf2617e`. It read decision IDs, contrast
group IDs, source/license references, independent-evidence references, and
audio asset ancestry/identity metadata. It did not read Parquet rows, audio,
questions, options, targets, predictions, or the separate held-out set.

For each contrast group, the audit closes over parent assets, then joins
groups sharing any asset ID, recorded original-recording ID,
`recording_group_id`, byte SHA-256, or PCM SHA-256. It records counts only;
group IDs and asset IDs are not written to the result. A connected component
from this metadata is a conservative candidate resampling unit. It is **not**
claimed to equal the benchmark evaluator's official `component_id`.

The provenance decision schema contains an independent-evidence reference,
but no `component_id` field. Therefore the correspondence between
`independent_evidence_id` and the evaluator's official `component_id` remains
unverified. Contrast-group IDs alone cannot establish that mapping.

## Rights and admission status

The 83-group cohort passes only the recorded-license-string allowlist plus
complete contrast-group and parent-license closure used by the prior screen.
It remains `REVIEW_NOT_ADMITTED` because:

- only 83 of the 309 candidate audio assets and parents contain creator or
  track-credit metadata;
- source revisions are absent for all public decisions;
- 50 of 309 candidate asset/parent rows lack an upstream URL;
- 242 rows are labeled VCTK in the provenance trace while the publisher's
  source-license table calls that family VoiceBank; and
- independent-evidence IDs are not mapped to the scorer's official
  component IDs.

The public benchmark is exposed and is not eligible for fitting, tuning,
calibration, or repeated evaluation. No answer-bearing data was opened here.
The separate 8,000-item held-out set remains untouched.

## Audit execution and preservation

The first rerun attempt (`attempt-05`) passed the root `source_licenses.json`
instead of the recorded-license registry. The auditor failed closed and
retained a zero-candidate result. That output is preserved and was not used.
The corrected `attempt-06` used the pinned provenance `recorded_licenses.json`
whose SHA-256 matches the prior source receipt; it reproduced the prior 83
allowlist groups / 1,416 decisions and added the source-identity aggregates.
Both attempts are local, separate, and immutable.

- Source decision trace SHA-256:
  `4b2c2fc262493e9405fb742c238a1a375a6b845f8c7d2b58e18c2023a7fd3366`
- Source audio-asset trace SHA-256:
  `6c6106241b432432ece28bb6816dacacb0cae55c0c71572722aa5133ee6f5fe0`
- Recorded-license registry SHA-256:
  `651d859236a84e63e35c0d23c333898497b3c6b9b1570c15288e523585cf32ab`
- Metadata receipt SHA-256:
  `785cfccd49af276228e148bf7a282a4ff6836701ac27aefdc9de51c4e8d12ec4`
- Auditor implementation SHA-256 for attempt-06:
  `d5f25e2b4cc59a1ab4c370ac2ed01685f5db184dd8444a1aea4c8fda9d17ef64`
- Attempt-06 output SHA-256:
  `3be241278096da0d36fdf659bf839f9f7737996c39b67ea26578fe71397c7897`
- Local output:
  `C:\CodexArtifacts\pretrained-reuse-r2\audiodecisionbench-source-screen-20261130-attempt-01\asset-license-audit-attempt-01\rights-audit-attempt-06.json`

Focused CPU tests: 5 passed. Ruff check and formatting passed. The repository
receipt contains aggregate counts only; the full local audit JSON is retained
outside Git.

## Decision

Do not run inference or open the public answer-bearing data. First obtain an
authoritative mapping from independent-evidence IDs to official component
IDs, resolve the VCTK/VoiceBank attribution and revision gaps, and verify
per-asset attribution. If these remain unavailable, reject this benchmark for
the product path. Seek a separate rights-cleared source with human-grounded
labels and source groups frozen before any model evaluation.

