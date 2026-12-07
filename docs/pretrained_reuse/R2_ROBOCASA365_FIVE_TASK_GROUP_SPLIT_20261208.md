# RoboCasa365 five-task fresh-scene split — 2026-12-08

## Finding

Combining the four previously screened RoboCasa365 pretraining tasks with the
already acquired, unfit `GetToastedBread` TRAIN archive yields **243 unique
scene groups absent from the same 14 prior local archives**. A deterministic
group-first 80/20 split gives 194 TRAIN groups and 49 validation groups, with
no scene group assigned to both. The five task archives have 1,572 unique
video-file SHA-256 values and no exact video duplicate across task archives.

This clears the project's provisional 200-group *cohort* screen for a small
robotics Path A pilot. It does not mean 200 groups remain for fitting after the
split, nor does it clear the source for product-quality training. Validation
support is only 8–14 fresh scene groups per task; the split is exploratory and
not adequate for a 95–98% general Omni quality claim.

## Data and grouping

- Dataset: NVIDIA PhysicalAI Robotics Manipulation Kitchen Demos, pinned
  revision `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, dataset terms CC BY 4.0.
- Tasks: ChooseRipeFruit, MultistepSteaming, PortionOnSize, SizeSorting, and
  GetToastedBread.
- The four-task collection has 386 unique scene groups; GetToastedBread has 98.
  Their combined candidate union has 460 groups. Of these, 217 occur in the
  pinned prior local archive inventory, leaving 243 for this candidate cohort.
- Twenty-five fresh scene groups appear in more than one of the five tasks.
  Every group is assigned once globally, so cross-task examples from a kitchen
  cannot leak across splits.
- The fresh cohort contains 277 episodes: 225 in TRAIN and 52 in validation.
  Task-level counts are:

| Task | Fresh groups | TRAIN groups / episodes | Validation groups / episodes |
|---|---:|---:|---:|
| ChooseRipeFruit | 50 | 42 / 43 | 8 / 8 |
| MultistepSteaming | 56 | 46 / 48 | 10 / 10 |
| PortionOnSize | 54 | 45 / 46 | 9 / 9 |
| SizeSorting | 49 | 35 / 36 | 14 / 14 |
| GetToastedBread | 59 | 48 / 52 | 11 / 11 |

The deterministic split ranks fresh scene-group IDs by SHA-256 of
`17:<scene-group>`, assigns the first `ceil(20%)` to validation, and assigns
the remainder to TRAIN. The full group lists are preserved outside Git in the
hash-pinned machine artifact referenced by the [manifest](../../manifests/pretrained_reuse/robocasa365-five-task-group-split-20261208.json).

## What the data can and cannot test

These archives provide three camera views, 16-dimensional proprioceptive
state, 12-dimensional continuous action demonstrations, sparse rewards, and
terminal flags. This gives a narrow way to test a shared frozen visual/state
representation with action and outcome heads. It does **not** provide audio or
supplied-option probability targets, so it cannot validate the full product
contract.

The 64 `MultistepSteaming` instruction variants remain sparse: many have zero
or one fresh scene group. Treating every instruction or frame as an independent
task/sample would exaggerate evidence. `GetToastedBread` has a pinned simulator
labeler for five task stages, but those privileged labels were not generated
here and are not independent human judgments. Rewards are sparse and terminal
flags identify episode endings; neither should be interpreted as a dense
human quality label.

## Provenance and limits

The group split combines existing verified audit outputs rather than reopening
or changing the source archives:

- Four-task collection audit SHA-256:
  `8fdcbd84d7315b6b119dc2bb17e93fa039373e4c5c0e4086437987774a8f4cd4`.
- GetToastedBread audit SHA-256:
  `c984261cd15de702a2ae488df3b0d42b583c1339cdf55106d36c72a65b16c2ac`.
- Five-task source receipt SHA-256:
  `46ecba65c3e90d4b3d490e4f10e50d22ebefb135ff5b1d15513c9de14e17e3cc`.
- The two audits record the same 14 prior archive paths, sizes, episode counts,
  and video counts. Their report hashes, source revisions, task receipt hashes,
  group IDs, and video hashes are validated by the new CPU-only aggregator.

Reproduction command (use a new, nonexistent output path):

```powershell
C:\CodexArtifacts\venvs\embeddinggemma2-v518\Scripts\python.exe `
  scripts/pretrained_reuse/prepare_robocasa365_five_task_split.py `
  --four-task-audit D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-decision-task-quality-screen-20261207-attempt-01\quality-audit.json `
  --toast-audit D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-get-toasted-bread-data-audit-20261207-attempt-01\quality-audit-v2.json `
  --receipt D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-five-task-union-20261208-attempt-01\input-receipt.json `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-five-task-union-20261208-attempt-03
```

A direct combined raw-archive rerun was attempted but the available local
Python environments do not contain `pyarrow`; no package was installed and no
archive was changed. The combined result is therefore a consistency aggregation
of the pinned prior audit outputs, not a fresh reparse of Parquet. This is
explicitly retained as a limitation. No model, feature cache, fitting,
validation scoring, GPU, cloud, or paid compute was used.

The result is a **candidate split for a controlled pilot**, not authorization
for a full five-task training run. Before fitting, the next data gate is to
audit per-task and per-split action/reward/done support from the exact fresh
episodes and define task-specific controls. No existing archive, feature cache,
run, checkpoint, legacy worktree, or sealed audit was modified or read.
