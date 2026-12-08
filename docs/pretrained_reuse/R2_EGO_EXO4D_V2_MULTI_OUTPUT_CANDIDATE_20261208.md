# Ego-Exo4D V2 multi-output data candidate — 2026-12-08

## Decision

`PROMISING_CANDIDATE; NOT_ADMITTED; LICENSE_APPROVAL_REQUIRED`.

Ego-Exo4D V2 is the closest currently identified source for testing the
shared-temporal-representation idea with distinct task-specific losses. Its
official documentation describes synchronized video, audio, IMU, language,
keystep, body/hand pose, and object-mask annotations. These are promising
supervision types, not evidence that a multi-head model will improve quality.

The user previously instructed that this source may be used only after their
approval. The publisher requires a license agreement accepted by an individual
or authorized institutional signatory before accessing data or annotations.
No agreement has been accepted, no account action has been taken, and no gated
metadata, annotations, or media has been accessed. This report uses only the
publisher's public documentation.

## Publicly documented release and targets

The current official documentation identifies release V2 and reports 5,035
takes and 1,286.30 hours of video. It describes more than 800 participants in
the overview; the V2 changelog lists exact counts of 3,072 train, 842
validation, and 1,121 test takes. The original CVPR paper reports 740 camera
wearers, so participant totals are not treated as reconciled or as independent
groups until the V2 metadata is audited.

Available aligned channels and potential task labels include:

- first-person and third-person video, with synchronized 7-channel audio and
  IMU;
- participant `Narrate & Act` descriptions and time-indexed atomic action
  descriptions;
- procedural keysteps and task labels;
- human-generated and automatic 2D/3D body and hand pose annotations;
- expert commentary, ratings, and object segmentation annotations.

An eventual bounded experiment could compare a shared frozen temporal input
representation with (a) a task/keystep Decision head, (b) a motion/pose head,
and (c) an action-description head. It should first establish that the chosen
labels are temporally valid and nonredundant. This dataset does not by itself
provide a labeled drawing-generation target, and neither spectral audio loss
nor speech generation should be claimed from the presence of audio.

## Gates before admission

1. The user personally accepts the current publisher agreement, or an
   authorized institutional signatory accepts it. The publisher says access
   includes research and commercial use but has redistribution and other
   restrictions; the exact agreement must be reviewed before the project
   treats the data or derivatives as admissible.
2. Pin the V2 metadata, annotation, and downloader revisions/hashes obtained
   after approved access. Do not use the public train/validation/test labels
   for tuning until the task-specific split policy is frozen.
3. Audit participants, captures, sites, tasks, takes, and repeats. Split by
   participant and capture identity; verify no participant, capture, source
   recording, or normalized annotation crosses train, validation, and sealed
   audit. The public take counts do not establish independent-group counts.
4. Measure task-specific support, missingness, annotation provenance, and
   human/automatic label disagreement. Prefer human-verified targets; keep
   automatic pose as a separately reported noisy target.
5. Define a narrow decision contract and unimodal/fused, shuffled, and
   missing-input controls before fitting. Preserve all samples and report
   metrics per task and participant group.
6. Size the exact approved subset before media acquisition. The official
   downloader currently lists about 12,112.8 GB for its default parts and
   about 38,449.8 GB for all parts. No full-release download is appropriate
   for the available local storage.

Until these gates pass, do not add multi-output model branches on the strength
of this candidate screen. The existing RoboCasa experiments already show that
an auxiliary future-state loss can worsen its primary action metric; target
quality and independent groups must justify each added loss.

## Source record

- Release: Ego-Exo4D V2 (publisher version flag `v2`).
- Public overview: <https://docs.ego-exo4d-data.org/>.
- Public V2 changelog: <https://docs.ego-exo4d-data.org/changelog/>.
- Public data schema overview: <https://docs.ego-exo4d-data.org/overview/>.
- Access and license instructions: <https://docs.ego-exo4d-data.org/getting-started/>.
- Downloader part sizes and filters: <https://docs.ego-exo4d-data.org/download/>.
- Official CVPR paper: <https://openaccess.thecvf.com/content/CVPR2024/html/Grauman_Ego-Exo4D_Understanding_Skilled_Human_Activity_from_First-_and_Third-Person_Perspectives_CVPR_2024_paper.html>.
- Public source pages reviewed: 2026-12-08.
- Data/annotations accessed: no.
- License accepted: no.
- Training/evaluation/GPU: none.

