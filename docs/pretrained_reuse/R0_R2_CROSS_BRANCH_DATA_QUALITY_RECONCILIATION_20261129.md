# R0/R2 cross-branch data-quality reconciliation — 2026-11-29

This is a read-only reconciliation of open Path A / fusion pull requests. It
does not change their worktrees, artifacts, datasets, metrics, or PR state. The
purpose is to avoid repeating an architecture comparison before its task labels
and source groups support a useful conclusion.

## Cross-branch evidence

| PR / pinned head | Task and data condition | Measured result | Current interpretation |
|---|---|---|---|
| [#135](https://github.com/Unjuno/tiny-omni-decision/pull/135), `f7359fd64374d820fbb97f759b2594b9d118db23` | EgoViz video-to-IMU timestamp-match, 677 rows from 48 capture sessions; 4-fold group CV. Activity labels are model-generated, people independence is unknown, and the merged cache omits exact encoder checkpoint revisions. Source remains REVIEW. | Late fusion 41.80% Acc / 3.1182 NLL; cross-attention 35.01% / 3.1791; cross-attention plus future-IMU auxiliary loss 36.63% / 3.1507; fixed logit ensemble 41.06% / 2.7332. All learned NLL/Brier values are worse than uniform four-choice prediction (NLL 1.3863 / Brier 0.7500). | No architecture is promoted. This does not establish that cross-attention or auxiliary losses are generally ineffective: the task target is a timestamp match, source-label quality is unresolved, and the model provenance is incomplete. It does show that this dataset/run cannot justify a product fusion claim. Draft; GitHub checks passed. |
| [#134](https://github.com/Unjuno/tiny-omni-decision/pull/134), `daa86435d84f55c4032dc33339f25f66b3b1852b` | VizWiz answerability from image + question. Publisher train only; 15,392 train / 5,131 internal-validation rows, grouped by normalized question and exact image identity, with zero question/image/media overlap. CC BY 4.0. Train crowd conflicts/ties remain in data; 60-item train-only blinded visual-observability review is pending. | Joint 79.85% Acc / 0.4347 NLL; image-only 78.66%; text-only 73.07%; zero-image 73.05%; shuffled-image 65.82%. Unanswerable Acc is 45.6%. Later train loss fell while validation NLL worsened; each mode selected epoch 2. | This is the strongest current data-backed image+text candidate: controls support image use and repeated questions with opposite labels require image grounding. It is still a narrow answerability task, not broad VQA or Omni quality. Do not add capacity until the blinded observability review addresses label/image difficulty. Draft; both GitHub checks passed. |
| [#129](https://github.com/Unjuno/tiny-omni-decision/pull/129), `9df9b3be60f5f35c9d9862eb77a0a9010b96423f` | Project-created sub-SEVIR five-minute storm forecast; frozen DINOv2 features; event-grouped train/validation (3,969/998 events; 15,828/3,988 windows). Publisher validation/test and sealed audit unopened. | Satellite 85.58%, radar 88.97%, joint satellite+radar 89.62%; joint-minus-radar Accuracy interval [-0.78, +2.05] pp and NLL interval includes zero. Intact-vs-event-shuffled radar drops Accuracy by over 24 pp, showing the joint readout uses aligned radar. | Stronger task/split evidence than the EgoViz pilot, but no proven benefit from adding satellite to radar. Time reversal gives only weak evidence. Product target remains unmet. Draft; latest GitHub checks failed (public summary does not expose the cause; cause UNKNOWN), despite the PR description reporting local test success. |
| [#128](https://github.com/Unjuno/tiny-omni-decision/pull/128), `737ab7219a67adb67882fcbcedbf8d5b562ed17f` | FSD50K dev-tag annotation-presence task, four binary questions; uploader-grouped split, 3,981 validation clips. A missing tag is not verified acoustic absence; official eval unopened. | 95.43% macro Accuracy, but 84.37% balanced Accuracy and 70.53% macro positive recall; weakest label positive recall 60.49%. | High raw Accuracy is dominated by label prevalence / annotation convention. It is not general audio quality. Draft; CI passed. |
| [#123](https://github.com/Unjuno/tiny-omni-decision/pull/123), `3ece69aaa5974e57f1dcdcbd27680af01470db8e` | BERT-family reconciliation and one MiniLM-L6 Banking77 publisher-test evaluation. | 91.82% Accuracy on that text-only task; seven test rows overlap original train text and source-person groups are unavailable. The test is now exposed. | Keep BERT as a task-specific text reference. Do not use this result for selection, claim fresh transfer, or infer multimodal quality. A new text task needs a new group-disjoint split. |

## Data-first decision

The user's multi-output / cross-attention / auxiliary-loss proposal has already
received one bounded pilot in PR #135. That pilot is inconclusive about the
architecture because its data target and encoder provenance are weak, and its
probabilities are worse than uniform. Re-running the same design on the same
EgoViz cache would add little evidence. PR #129 provides a cleaner temporal
forecast split, but still does not demonstrate that two modalities outperform
the best single modality.

PR #134 is a promising image+text data candidate: its task labels have crowd
responses, exact image and question groups are held apart, and the controls
show sensitivity to image alignment. But its answerability target is still
ambiguous for a meaningful subset, the unanswerable class is weak, and human
visual-observability review has not happened. It is premature to scale its
model or infer general visual reasoning from its 79.85% result.

The pinned local review packet (`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-observability-packet-20261129-attempt-02`) was checked without opening the answer key: `review.html` exists (14,422 bytes; SHA-256 `ff3e3692f996c9dd983ae1be09d109938047d24ae9905524d32bcbe231e66db7`), and `responses.csv` contains 60 rows with zero reviewer fields filled (1,678 bytes; SHA-256 `8ef4d6638073e003759ca94a996671413b4de88cadfcf460d907d1486d24cb45`). Treat this CSV hash as the pre-review baseline; after review, freeze/hash the response file before reading the separate answer key.

Therefore:

1. Preserve the IntPhys four-shard comparison as a representation-coverage
   experiment only. Its positive-only train labels cannot supervise a
   possible/impossible Decision classifier, and the exposed dev set must not be
   reused.
2. Before another fusion or auxiliary-loss fit, require an admitted task with
   verified target provenance, underlying group identity, usable train and
   independent validation groups, and controls that establish whether both
   inputs are needed.
   For VizWiz, complete and hash the existing blinded train-only observability
   responses before deciding whether its difficult examples reflect annotation
   ambiguity, insufficient image evidence, or readout limitations; do not open
   its private answer key early or drop reviewed-hard examples.
3. Keep BERT-family comparisons limited to text Decision tasks. Use a new,
   group-disjoint task if another text comparison is warranted; do not revisit
   exposed Banking77 results or expect a text encoder to repair video/audio
   data issues.
4. Do not infer an Omni model quality result from the disjoint single-task
   results above. The shared Path A 196,254,874-parameter connection remains an
   untrained integration smoke; its 889,345-parameter decision readout still
   needs a valid common training/evaluation contract and measured task results.

## Scope limits

This audit used only public PR metadata and reports at the pinned heads above.
It did not download or open private run data, feature arrays, model weights,
validation labels beyond the reported summaries, publisher test data, or sealed
audit data. No training, model inference, GPU operation, package change, or
PR/worktree mutation was performed. The separate IntPhys shard-4 transfer was
left running and is not part of these PR results.
