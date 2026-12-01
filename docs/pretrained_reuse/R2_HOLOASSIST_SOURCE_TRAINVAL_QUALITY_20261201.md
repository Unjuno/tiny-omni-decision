# HoloAssist source and train/validation data-quality audit — 2026-12-01

## Disposition

`SCREEN_ONLY_NO_NEW_FIT`. HoloAssist has unusually relevant synchronized
video, audio, depth, pose, gaze, and IMU signals, with action-correctness and
conversation annotations. It is useful evidence for designing shared-latent,
multi-output Decision models. It is **not** an admissible new evaluation or
training cohort in this workstream: the repository roadmap says this line's
official train and validation groups were already exposed by prior experiments.
No fitting, checkpoint selection, test-label access, or sealed-audit access was
performed in this audit.

The user's proposed architecture is testable in principle as a shared temporal
representation with separate task heads and losses. It should not be treated as
validated by the existence of multiple annotation types. For a useful test,
each head needs a well-defined target, and the validation split must preserve
independent participant/pair groups. The present source release does not show
that property in its public split metadata.

## Pinned source evidence

- Official project repository: `holoAssist/holoassist.github.io`, commit
  `8e2f38a8a7f5846fb31ceee17be2e9186ee62cfb`.
- Pinned `data_links/README.md` blob:
  `f2525be53c10f7e16e3ed75cf32a33999277f68a`; downloaded bytes SHA-256
  `5409932a234e241ec3f7967e856f01b948725c4268edc1bb4923b124a29ebeb6`.
- Official license is CDLA-Permissive-2.0. The project page describes seven
  synchronized streams and links to 184.20 GB video, 144.62 GB compressed
  video, 560.46 GB depth, 2.45 GB gaze, 219.24 GB hand pose, 4.67 GB head
  pose, 4.63 GB IMU, and 111 MB labels. Only the small train/validation label
  file and split lists were used here; no media was downloaded.
- Split archive `data-splits-v1_2.zip`: 10,554 bytes, SHA-256
  `e10674e7ac32957386d5e88afa60acf3335251b92ba2f8cfb97a736dc85e1621`.
- Annotation file `data-annotation-trainval-v1_1.json`: 117,011,015 bytes,
  SHA-256 `cc7898b49958a62fe021ae2ffa53a709c3fd6f45fd3f893960b8aac6d13dfe9c`.
- The trainval file has 1,758 unique session names: 1,466 current train IDs,
  207 current validation IDs, and 85 IDs absent from all three current split
  lists. It has zero IDs matching the 438 current test IDs. Split ID hashes
  and aggregate counts are in the machine-readable receipt.
- No annotation fields identify participants, instructors, performers, or
  pairs. The paper describes 222 participants and 350 unique pairs, but those
  identities are not mapped to the session IDs in these public files.

Primary-source caveats:

- The paper describes a random per-task 70/10/20 session split and reports
  2,221 total sessions (1,545/213/463). The current v1_2 split files instead
  contain 2,111 IDs (1,466/207/438). The 110-session discrepancy is unresolved.
- A session-level split is not evidence of a participant/pair-disjoint split.
  With 222 participants forming 350 pairs, repeated people across sessions
  are plausible; actual cross-split participant overlap is UNKNOWN because the
  released IDs do not map to people or pairs. The repository's independent
  source-group gate cannot be claimed as satisfied.
- The current train split has 1,466 sessions, which clears the provisional
  1,000-example count only if a session is the task's example unit. The
  required 200 independent source groups remain UNKNOWN. Validation has 207
  sessions and is already exposed in this line.

Sources: [official project and download page](https://holoassist.github.io/),
[pinned official data instructions](https://github.com/holoAssist/holoassist.github.io/blob/8e2f38a8a7f5846fb31ceee17be2e9186ee62cfb/data_links/README.md),
[primary paper](https://arxiv.org/html/2309.17024), and
[CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/).

## Label and annotation quality findings

The audit script aggregates annotations only for current train and validation
IDs. It emits no transcript, narration, action sentence, or other free text.
The official test split was used only to verify ID separation; its annotations
were not present in the downloaded trainval file and were not opened.

Fine-grained action correctness is highly imbalanced:

| Split | Correct | Correct / total | Verbally corrected | Student corrected | Not corrected | Otherwise |
|---|---:|---:|---:|---:|---:|---:|
| Train | 118,482 / 124,759 | 94.97% | 3,328 | 2,593 | 81 | 275 |
| Validation | 16,966 / 17,905 | 94.76% | 540 | 359 | 11 | 29 |

Therefore an always-correct classifier already reaches about 94.8% raw
validation accuracy while detecting no mistakes. A headline accuracy near the
project's 95% target would be misleading. Any later task must report per-class
recall/F1, balanced accuracy, NLL/Brier, and mistake-specific performance;
the tiny `wrong action, not corrected` class also needs enough independent
groups before a stable estimate is possible.

The actual label strings are not fully consistent with the public schema
summary: the payload has `wrong action, corrected by student` where the
instructions say `corrected by performer`, and `otherwise` where they say
`Others`. Preserve the observed raw categories; do not silently merge these
without an explicit task definition.

Other observed quality checks:

- Fine-grained actions: 124,759 train / 17,905 validation; conversation:
  26,672 / 3,704; coarse action: 10,396 / 1,463; narration: 1,466 / 207.
- All 20 task names occur in both splits, but rare validation tasks have only
  one to three sessions. Report task-stratified uncertainty if this source is
  ever studied with a new, valid split.
- Event timestamps: 10 train and 2 validation intervals are nonpositive or
  negative; the remaining 163,283 / 23,277 intervals fit the available video
  duration check (50 ms tolerance).
- Conversation transcription text is mostly present (26,608 train / 3,694
  validation), with 64 / 10 unintelligible placeholders. Annotator confidence
  is missing or non-string for many events, so missing confidence must not be
  interpreted as missing transcription.

## What this says about the proposed architecture

A central temporal representation with task-specific outputs is a plausible
engineering hypothesis for this kind of data: for example, action correctness
classification, intervention/conversation-purpose classification, and future
hand-pose prediction use different losses and can encourage complementary
features. It is not a fair test of generic multimodal Decision quality by
itself. These labels describe a narrow assistive-manipulation setting, the
public split is not proven participant-disjoint, this validation is exposed,
and the dominant correctness label makes raw accuracy uninformative.

Cross-attention or recurrent temporal layers should be compared only after a
new, leakage-safe group split and task contract exist. Start with a frozen
pretrained representation and small task heads; compare against majority,
single-task, unimodal, and temporal-persistence baselines. Add a shared fusion
block or gradient-conflict method only if the data supports paired modalities
and the training-only diagnostics show conflicting task gradients. Do not
introduce generation losses (spectral/diffusion/imitation) unless the selected
source has corresponding output targets and intended product behavior.

## Decision and next gate

Keep HoloAssist as a source/task-design reference and retain its existing
results unchanged. Do not rerun the exposed 207-session validation, fit new
heads on this line, or claim that multimodal fusion is required. For the active
goal, continue seeking an unexposed source with: (1) permissive, pinned rights;
(2) timestamp-aligned synchronized inputs; (3) explicit task targets; (4)
participant/pair-disjoint IDs or a documented grouping key; (5) enough
independent groups; and (6) a genuinely both-input-required label with frozen
unimodal/missing/shuffled/stale controls. Only then run frozen-feature Path A
and measure a new candidate.

No model, feature, checkpoint, or media artifact was created. No GPU or cloud
compute was used. The downloaded public annotation and split files remain
outside Git under
`C:\CodexArtifacts\pretrained-reuse-r2-local\holoassist-source-preflight-20261201-attempt-01\`.
