# Egocentric video + sensor source access screen — 2026-12-03

## Decision

`HUBEGO_REVIEW_ACCESS_PENDING; WAKE_NOT_ADMITTED_FOR_ACTION_TARGETS`.

HubEgo-100K is the stronger new lead for a future video + IMU temporal
Decision task. Its public card reports many contributor groups, task diversity,
and timed action-step annotations. The repository is currently gated,
however, and the user previously specified that this source may be used only
after their approval. No access request, consent, or personal information was
submitted.

Wake Egocentric 100h is also currently gated according to the Hugging Face Hub
API. Its public card says it has no audio and its hand/state/action arrays are
zero-filled throughout. It therefore does not provide a valid action target in
this release. Do not treat task titles alone as ground-truth action labels.

Neither source is admitted for fitting. The product goal still requires text,
image, audio, and video decisions; HubEgo could only supply a video/sensor
temporal task and cannot establish the full multimodal goal by itself.

## Pinned public metadata

| Source | Revision | Publicly stated scale and targets | Rights/access status |
|---|---|---|---|
| HubLabs/HubEgo-100K | `2cd099f4db2b36d26b9c01aca4784c17a30753f2` | Release 3 card: 30,120 hours, 216,372 episodes, 24,333 contributors, 57 task types, 35 action families, task descriptions/instructions, and timed action steps; RGB + IMU | CC BY 4.0; Hub API says `gated: auto`; access form asks for name, affiliation, country, intended use, attribution, and update consent |
| wake-inc/egocentric-100h | `b4d2fe6bab57e83fce2edb3a1178f0660428057e` | 100.31 hours, 926 episodes, 448 contributors, 160 tasks; RGB + IMU; card says no audio and no tracked hand/action stream | Apache-2.0; Hub API says `gated: auto`, while the public card describes public/free download; resolve this discrepancy before any file access |

Source records: [HubEgo card at pinned revision](https://huggingface.co/datasets/HubLabs/HubEgo-100K/tree/2cd099f4db2b36d26b9c01aca4784c17a30753f2), [HubEgo public API metadata](https://huggingface.co/api/datasets/HubLabs/HubEgo-100K), [Wake card at pinned revision](https://huggingface.co/datasets/wake-inc/egocentric-100h/tree/b4d2fe6bab57e83fce2edb3a1178f0660428057e), and [Wake public API metadata](https://huggingface.co/api/datasets/wake-inc/egocentric-100h).

## Data-quality implications

- The scale figures above are publisher-card claims, not an independently
  verified split-level audit.
- HubEgo's stable salted contributor IDs could support contributor-disjoint
  grouping, but task and environment overlap, per-class support, annotation
  ambiguity, and overlap with prior project use remain unverified.
- A candidate target could be next-step/action-family choice conditioned on
  the observed video/IMU history and the episode instruction. This is a
  project-created Decision adaptation, not the publisher's released
  calibrated option-probability task.
- Any eventual split must hold out contributor groups and audit task/template
  overlap. The source's test/held-out material must remain unopened during
  iteration.
- HubEgo has no confirmed audio stream in the public card reviewed here;
  therefore it cannot establish audio-video complementarity or satisfy the
  four-modality objective.
- Wake's zero-filled `observation.state` and `action` columns must be excluded
  from supervision and model inputs unless a later source revision proves
  otherwise. Its task text plus video/IMU would require a separate, valid
  target contract.

## What was and was not accessed

Only public dataset cards and Hugging Face repository metadata were read at the
two exact revisions above. No gated repository file, parquet, split list,
annotation payload, media, checkpoint, test label, or sealed audit was opened.
No dataset license/access gate was accepted, no identity details were
submitted, and no data or model was downloaded or fitted.

## Next gate

Proceed with HubEgo only after the user has approved access through their own
Hugging Face account. Then audit a bounded metadata-only train/validation
subset first: verify contributor and environment group isolation, task/label
support, independent group counts, prior-project overlap, and exact sample
hashes before acquiring any media. If access is not approved, keep it excluded
and continue with already authorized sources. Do not use the public test split
or treat publisher scale as evidence of task quality.
