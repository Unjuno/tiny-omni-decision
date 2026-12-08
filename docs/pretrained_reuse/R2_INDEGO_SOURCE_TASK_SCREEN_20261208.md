# IndEgo source/task screen — 2026-12-08

## Disposition

`PROMISING_MULTIOUTPUT_EGO_VIDEO_CANDIDATE; NOT_ADMITTED_FOR_FIT_YET`.

IndEgo is unusually close to the proposed shared representation with distinct
output losses: synchronized egocentric/exocentric video, audio, narration,
gaze, hand pose, motion, and procedural/mistake annotations. A narrow task
could predict a mistake-risk probability plus a future action/step or
continuous hand/gaze target. Those branches would have separately meaningful
targets and could send gradients to the shared latent. The source evidence
does not yet support treating its many files or frames as independent
examples, or claiming broad product quality.

## Pinned metadata-only audit

- Hugging Face dataset revision:
  `FraunhoferIPK/IndEgo@c822468b5e0c9c42ebbf2939d3be936c2b203704`.
- Hub API reports public, ungated, `cc-by-4.0`; the pinned tree lists 22,890
  paths and the repository page reports 18.9 TB. No payload file was fetched.
- The pinned README still displays an “UPDATE IN PROGRESS” warning that paths
  and folder names are changing. Its stated ETA of 14 March 2026 has passed;
  the current card does not say the restructuring is complete.
- The canonical sorted path-list SHA-256 is
  `4b180a1ab8ea78d4921540e459f9315c50b7d14309a2137d9fadc2491cbc393f` (all
  paths sorted with ordinal string order before UTF-8/LF hashing).
- Within `Mistake_Detection/Task_1` through `Task_25`, the pinned path list
  contains 4,155 media paths: 3,060 `.mp4` and 1,095 `.vrs`. The filename
  pattern yields only seven distinct participant tokens across this subset
  (`01`, `02`, `14`, `15`, `16`, `17`, `18`); individual tasks contain 3–6
  of those IDs. This count is derived from names, not decoded metadata, and
  does not verify every recording's identity.
- The paper describes 20 participants across the full dataset, written
  consent for collection/storage/publication, and multiple synchronized
  modalities. The 20-person figure must not be attributed to this narrower
  Mistake Detection subset.

The machine-readable receipt, including per-task path counts and the
participant-token parser result, is
[`indego-source-task-screen-20261208.json`](../../manifests/pretrained_reuse/indego-source-task-screen-20261208.json).

## Data quality and task limits

- The paper reports approximately 38% correct and 62% recordings containing
  at least one mistake. Mistakes include both planned and unintentional
  events. This is a useful task shape, but it does not establish human-rater
  reliability for mistake labels or a real-world safety-risk probability.
- On a separate three-hour sample, the paper reports keystep Krippendorff
  alpha `0.97`, strict fine-grained verb+noun alpha `0.25`, and alpha `0.54`
  after grouping similar labels. These figures are not mistake-label
  agreement scores and must not be substituted for them.
- The paper's reported multimodal ablations are context-dependent. Joint
  egocentric+exocentric views slightly improve its reported mistake-detection
  F1 over single views, while adding audio/gaze can help or hurt depending on
  the task and environment. Treat these as publisher baselines, not an
  independent replication.
- Filenames encode user, task, location, and correct/mistake condition. Any
  future model input must strip path and filename identifiers so the target
  cannot leak. Keep correct/mistake repetitions for the same participant and
  task together during split construction.
- For an unseen-participant claim, the audited Mistake Detection subset has
  only seven apparent participant groups. That is too small for a stable
  broad quality claim or a precise group-level uncertainty estimate. The
  source is collected at one institutional facility; many recordings are
  related task repetitions, not new independent sites or people.
- The large repository, unfinished path reorganization, and current local
  storage headroom make acquisition inappropriate. At 2026-12-08 09:41 JST,
  C: had 3,221,073,920 bytes free; preserving the existing 2 GiB reserve leaves
  about 1 GiB for new artifacts. The Hub path API did not provide exact
  per-file sizes in this query, so subset storage feasibility is UNKNOWN. A
  bounded subset would still require a new pinned post-reorganization revision,
  exact file sizes, task/participant identity reconciliation, and a group-first
  split before media acquisition.

## Recommended next gate

Retain IndEgo as a high-priority source lead for the shared-latent,
modality-specific-loss hypothesis, but do not download media or fit a model
from this revision. Revisit only after the publisher removes the restructuring
warning and a metadata-only reconciliation establishes a feasible, legally
usable subset with identities and group-safe train/validation/audit assignment.
The first candidate task should have a fixed mistake Decision target and a
separate future-action or hand/gaze target; report each loss separately and
compare single-output versus shared multi-output training on the same groups.
The published benchmark/test labels must not be used for iterative model
selection.

This screen read the pinned public README, paper, and Hub path metadata only.
It did not fetch annotation payloads, media, features, or model weights; no
test or sealed-audit labels were accessed. No training, evaluation, GPU use,
or user-data submission occurred.

## Primary sources

- [Pinned IndEgo dataset card](https://huggingface.co/datasets/FraunhoferIPK/IndEgo/blob/c822468b5e0c9c42ebbf2939d3be936c2b203704/README.md)
- [IndEgo NeurIPS 2025 paper](https://papers.nips.cc/paper_files/paper/2025/file/8e5dc5969a6174fcaaececd890c7f59b-Paper-Datasets_and_Benchmarks_Track.pdf)
- [Pinned Hub tree](https://huggingface.co/datasets/FraunhoferIPK/IndEgo/tree/c822468b5e0c9c42ebbf2939d3be936c2b203704)
