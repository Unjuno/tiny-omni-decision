# HoloAssist train/validation integrity audit — 2026-12-02

## Disposition

`CANDIDATE_NOT_ADMITTED_SPLIT_IDENTITY_AND_RELEASE_MISMATCH`. HoloAssist is
the strongest newly reviewed task-aligned synchronized AV+sensor source: the
publisher describes RGB, depth, hand/head pose, gaze, IMU, audio, text and
human-annotated mistake/intervention targets under CDLA-Permissive 2.0. The
current release does not pass our data-integrity gate. Its split lists disagree
with the paper and the train/validation annotation export, and the released
annotation schema has no participant or pair identity. Do not train or call
these splits independent-subject evaluation.

## Official data and labels

The paper reports 222 people, 350 instructor-performer pairs, 2,221 sessions
and 20 tasks. Fine actions are labeled correct or mistake; dialogue has speaker
role and intervention purpose. The paper describes professional annotation,
self-review, independent review, targeted text review and systematic checks.
This is a good provenance signal, though no inter-annotator agreement number
is given.

Mistakes are rare. Train has 118,482/124,759 correct actions; validation has
16,966/17,905. In the specific `Wrong Action, not corrected` class, train has
81 events and validation has 11. Preserve the separate `otherwise` label until
its meaning is clarified. Counts are nested events, not independent samples.
Audio or text can reveal an intervention target directly, so any future task
needs a frozen prediction time, leakage controls and matched modality ablations.

## Pinned files and split check

Only the official train/validation annotation JSON and official split-index ZIP
were downloaded. No media, test annotations, model features or checkpoints
were accessed.

External location:
`D:\CodexArtifacts\pretrained-reuse-r2-local\holoassist-trainval-label-audit-20261202-attempt-01\`

| File | Bytes | SHA-256 | Server metadata |
|---|---:|---|---|
| `data-annotation-trainval-v1_1.json` | 117,011,015 | `CC7898B49958A62FE021AE2FFA53A709C3FD6F45FD3F893960B8AAC6D13DFE9C` | ETag `"0x8DC8C9D769BBF54"`; modified 2024-06-14 |
| `data-splits-v1_2.zip` | 10,554 | `E10674E7AC32957386D5E88AFA60ACF3335251B92BA2F8CFB97A736DC85E1621` | ETag `"69f4b772-293a"`; modified 2026-05-01 |

The split lists have no duplicate IDs and are pairwise disjoint:

| Split | Sessions |
|---|---:|
| train | 1,466 |
| validation | 207 |
| test (IDs only; labels not acquired) | 438 |

The lists total 2,111 sessions, 110 fewer than the paper's 2,221 (paper
counts: 1,545/213/463). The train/validation JSON contains 1,758 unique
`video_name` records: 1,466 match train, 207 match validation, and 85 match
none of the three split lists. Exclude those 85 labels until the publisher
explains their status. A read-only HEAD check of the official data host found
no `data-annotation-trainval-v1_2.json`, `.zip`, or `.7z` endpoint (all 404);
the project page links only to the v1_1 train/validation JSON. This makes a
stale annotation release plausible, but does not establish why the 85 sessions
were dropped or whether another v1_2 file exists. Test labels were not
requested.

JSON fields are `batch`, `events`, `taskId`, `taskType`, `videoMetadata`, and
`video_name`; none identifies a participant, pair, subject, performer or
instructor. The paper states that 222 people form 350 pairs, meaning people can
recur across pairs. The official split is random per task, not person/pair
disjoint. Do not infer identities from video. A lawful, documented grouping
key is needed before fitting or evaluating person generalization.

## Why the candidate remains closed

1. The annotation/split version mismatch and 85 unmatched labeled sessions are
   unexplained.
2. Person/pair overlap cannot be tested from the available annotations.
3. Mistake labels are imbalanced; the rarest validation class has only 11
   events, so calibration and rare-error recall would be uncertain.
4. This is specialized assistive procedural work, not generic four-modality
   Decision quality. Each input must show value under matched ablations.

Next: seek a documented explanation for the unmatched sessions and a
permitted pair/person grouping key. No external message was sent. If unresolved,
retain HoloAssist as source/label evidence and continue the search.

## Reproducibility

Aggregate results and hashes are in
[`holoassist-trainval-integrity-20261202.json`](../../manifests/pretrained_reuse/holoassist-trainval-integrity-20261202.json).
The dataset files are outside Git. No GPU, cloud or paid compute was used.

Sources: [official project and license](https://holoassist.github.io/),
[dataset README](https://holoassist.github.io/data_links/README.md),
[paper](https://arxiv.org/abs/2309.17024),
[CDLA-Permissive 2.0 terms](https://cdla.dev/permissive-2-0/).
