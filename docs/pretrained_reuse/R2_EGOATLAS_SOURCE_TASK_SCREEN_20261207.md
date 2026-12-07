# EgoAtlas-100h metadata-only source/task screen — 2026-12-07

## Decision

**`PROMISING_PRODUCT_DATA_CANDIDATE_METADATA_ONLY_ACCESS_PENDING`.** EgoAtlas has a stronger fit to the product's temporal video-plus-sensor direction than the NC-only PULSE source: the publisher states CC BY 4.0 permits commercial model training, and reports 422 workers, 109 sites, task annotations, stereo video, synchronized IMU, and per-frame visual-inertial head pose. The stated 5,439 episodes and 100 hours are not independent examples, and the actual metadata, labels, and splits have not been inspected. This is a source lead, not an admitted training corpus or evidence of task quality.

The repository is manually gated. Its public card asks for full name, work email, affiliation, intended use, and product/research area before access. No personal information was submitted and no access request was made. The full export is publisher-estimated at 1.41 TB, so no acquisition is justified before the task and an affordable, group-disjoint subset are established.

## Pinned source and public claims

- Dataset: [fpvlabs/ego-atlas-100](https://huggingface.co/datasets/fpvlabs/ego-atlas-100)
- Hub API revision: `024aebf5a32d9c05462ef114a511e71b57cc9296` (resolved from the repository API on 2026-12-07; gated `main` at the observed revision).
- Pinned README SHA-256: `406802162cf8da7235d38fadcc7e7eef1bfaf007b74180e950db511aa9441884`.
- License declared in README and Hub card: CC BY 4.0; the publisher explicitly states commercial research, training, and evaluation are allowed with attribution.
- Access gate: manual approval after submitting personal/work contact details and use information. The data card says workers consented; individual consent scope, site/employer terms, and downstream product restrictions have not been independently reviewed.

Publisher-reported scale is 100 hours and 5,439 episodes (30 seconds to 30 minutes, median 44 seconds), spanning 109 sites, 21 industries, 55 scenarios, 275 scene types, 330 canonical tasks, and 422 workers in 106 job titles across five countries. No single site reportedly contributes more than 4.7% of hours and no single task more than 3.7%. These are source-card claims, not counts recomputed from the gated episode metadata. Worker IDs, task identities, and group overlap must be verified before treating 422 as the effective number of independent groups.

Each episode is described as rectified stereo 1920×1080 video at 30 fps, time-aligned IMU, and frame-by-frame 6-DoF head pose. It has no audio. One fifth of the time is reported from a six-camera rig. The medium contains worker-perspective footage from actual workplaces; a future task must exclude person identification, tracking/profiling, sensitive-attribute inference, and worker surveillance, consistent with the publisher's acceptable-use statement.

The card reports human-reviewed VLM-proposed task boundaries/descriptions and automatic file checks for synchronization, calibration, frame timing, IMU coverage, labels, and checksums. It does not provide reviewer counts, inter-rater reliability, annotation error rates, or blind expert adjudication in the public metadata inspected here. Task labels and metadata could support a narrow temporal activity/skill decision, but no supplied-option calibrated Decision benchmark is established. Label semantics, granularity, class/task support, ambiguities, repeated-task leakage, and achievable accuracy remain unknown.

## Data-first admission gates

Before requesting access or acquiring any bytes beyond the public pinned card, the project needs a concrete candidate task and an achievable storage plan. If the user chooses to authorize an access request through their own account, the next gate is a read-only metadata audit of the exact revision: verify worker, site, task and scenario IDs; count each unit; inspect label schema and annotation provenance; identify per-modality availability; check split/group overlap; and find whether a compact source-approved subset can preserve at least 1,000 examples and 200 independent groups for one task. Freeze whole workers and preferably sites as groups. Include video-only, IMU-only, joint, zeroed/shuffled/time-offset controls before claiming that fusion helps.

Do not download the 1.41 TB export or submit personal information as part of this screen. Do not interpret the source's sample claims as a quality pass.

## References

- [Pinned EgoAtlas-100h README](https://huggingface.co/datasets/fpvlabs/ego-atlas-100/blob/024aebf5a32d9c05462ef114a511e71b57cc9296/README.md)
- [Hub API metadata at the pinned revision](https://huggingface.co/api/datasets/fpvlabs/ego-atlas-100/revision/024aebf5a32d9c05462ef114a511e71b57cc9296)
- [CC BY 4.0 license text](https://creativecommons.org/licenses/by/4.0/)
