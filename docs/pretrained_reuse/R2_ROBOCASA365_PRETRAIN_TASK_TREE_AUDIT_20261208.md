# RoboCasa365 pinned PRETRAIN task-tree audit — 2026-12-08

## Result

The pinned NVIDIA PhysicalAI Robotics Manipulation Kitchen Demos repository
contains a broader candidate scope than the five tasks in the current Path A
probe: its PRETRAIN tree lists 235 composite and 65 atomic task directories.
This is task-directory coverage only. It does not establish how many unique
episodes or independent scene groups remain after excluding all previously
used data, whether labels are balanced or semantically correct, or whether a
group-first validation split can support reliable quality claims. No new task
is admitted for fitting by this inventory.

## Source pin and method

- Dataset repository: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`.
- Revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`.
- Query: Hugging Face dataset tree API, `recursive=false`, for
  `pretrain/composite` and `pretrain/atomic` only.
- The raw directory-list responses are preserved outside Git under
  `D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-pretrain-task-tree-20261208-attempt-01\`.
- The response hashes and counts are recorded in the companion receipt.

| PRETRAIN partition | Task directories |
|---|---:|
| Composite | 235 |
| Atomic | 65 |
| **Total** | **300** |

The tree query read PRETRAIN task-directory names. A bounded schema smoke then
read exactly three small metadata files for `pretrain/composite/ToastBagel`
at the same revision: `lerobot/meta/info.json` (4,657 bytes; 103 episodes,
107,038 frames, 20 Hz), `lerobot/meta/episodes.jsonl` (16,015 bytes; 103 rows),
and `lerobot/extras/episode_000000/ep_meta.json` (12,594 bytes; layout 24,
style 15). The first row of `episodes.jsonl` exposed that TRAIN episode's task
instruction; it was not used for task choice or quality claims. The episode
metadata JSON includes other fields, but only its top-level keys and
`layout_id` / `style_id` were inspected. Their byte counts and SHA-256 values
are in the receipt; the files remain outside Git.

This identity `24:15` is now marked exposed and must be assigned TRAIN or
excluded from any future validation/audit split. The schema smoke does not
establish the identity coverage of the other 299 task directories. No label,
Parquet, video, sensor stream, model, or checkpoint was read. The five
previously studied tasks and all other prior RoboCasa source archives remain
excluded from any claim of new data until scene/group identities are
reconciled globally.

## Target-directory exposure correction

An exploratory request accidentally listed names under the separate `target`
directory. Those target-task directory names are treated as exposed. They are
not reproduced in this report or receipt and must not be used for task choice,
sampling design, training, model selection, or quality claims. No target
subdirectory contents, per-task metadata, labels, media, or predictions were
accessed; no comparison of target and PRETRAIN membership was performed.
Future inventory work for this lead is restricted to PRETRAIN paths.

A full recursive PRETRAIN tree enumeration was also attempted through the
Hub library. After more than four minutes the process still had an established
HTTPS connection, no output artifact, and zero process I/O over a five-second
check. Only that agent-started metadata process was stopped; the external GPU
process was untouched. Use targeted PRETRAIN directory queries for the next
inventory pass.

## Resource snapshot and limits

At 2026-12-08 11:32 JST, read-only monitoring found external process PID 4528
using 8,259 MiB of the 16,384 MiB RTX 3080 Laptop GPU. Two utilization
observations were 36% and 56%; they are snapshots, not a throughput estimate.
C: had 2.85 GiB free, D: 34.99 GiB, and host available physical memory was
about 4.00 GiB. No process was stopped, no GPU job was started, and no model
or media was loaded.

## Next data gate

Before selecting or fitting more tasks, inspect only PRETRAIN group metadata
at the same pinned revision and reconcile `layout_id:style_id` against all
prior local RoboCasa archives. Freeze a single global group-first split across
the chosen task mix, then audit task-specific target types, support, and
sampling coverage. Stop if the resulting independent validation groups or
rights/identity evidence are inadequate. Do not use target task names to
choose the task mix.
