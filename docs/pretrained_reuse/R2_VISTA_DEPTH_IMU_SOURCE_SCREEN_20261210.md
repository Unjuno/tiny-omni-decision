# VISTA public depth+IMU source screen — 2026-12-10

## Decision

Classify VISTA as a `LOW_POWER_RESEARCH_CANDIDATE`, not an admitted
product-quality source. Its task design is unusually relevant for a controlled
video/depth-plus-sensor complementarity probe: it includes deliberately similar
actions whose fine hand motion may be difficult to distinguish from broad
visual motion alone. However, the public cohort has only 20 participants, below
the provisional 200 independent-group threshold for a task quality PASS. The
public visual stream is depth plus anonymized skeleton coordinates, not raw RGB
video. The repository requires login to access all files, including its
README; no login, access request, or payload access was attempted.

## Pinned public-source evidence

- Paper: Fiorini et al., *The VISTA datasets, a combination of inertial
  sensors and depth cameras data for activity recognition*, Scientific Data
  9, 218 (2022), DOI `10.1038/s41597-022-01324-3`.
- Dataset repository identifier in the paper:
  `10.17032/shu-180021.16` (Sheffield Hallam University Research Data Archive).
- The paper says the **Public dataset** is under CC-BY. It contains anonymized
  SensHand inertial data, depth images from two views, and skeleton coordinates
  extracted from RGB. The restricted “Dataset on request” contains raw RGB and
  depth and is limited to research under a Data Processing Agreement. This
  screen considers only the public, anonymized scope.
- The paper reports 20 participant IDs (`s_user1` through `s_user20`), 10
  intentionally similar single actions, five combined daily-activity scenes,
  7,682 action instances in the training phase, and 3,361 instances in the
  testing phase. Each participant completed both acquisition phases; the
  publisher's phases therefore do not supply a participant-independent split.
- The paper notes that it merged training and testing phases in its own
  baseline because acquisition differed while labels covered the same ten
  actions. Do not reuse that mixed split for a generalization claim.

## Task fit and data limits

The 10 action labels include five pairs designed to have similar broad
movement but different fine movement/grip: brush teeth/eat with fork, drink
from glass/talk on phone, read book/relax on couch, write on paper/use laptop,
and sweep/walk. The public data pairs depth/skeleton evidence with wrist and
finger inertial sensing. This makes a narrow action-choice task suitable for
video-only, IMU-only, fused, missing-sensor, shuffled-sensor, and time-offset
controls, if the public payload can later be accessed and its schema verified.

The apparent count of 11,043 instances/windows in the paper's engineered
analysis is not an independent sample count: windows overlap by 50%, and all
records originate from only 20 people. Under the current provisional R0 policy,
fewer than 200 independent groups forces the quality gate to `UNCERTAIN`, even
if row-level accuracy is high. A participant-held-out pilot might still test
whether pretrained depth/video and sensor features can complement one another,
but it cannot establish the project's 95%/98% target or broad human-motion
generalization. The source is not a substitute for RGB-video or audio coverage.

No model, feature, or GPU run is warranted yet. Before any pilot, obtain the
public-data access through an authorized account, pin the exact repository
revision and file checksums, verify CC-BY scope for the payload, inspect label
and synchronization integrity, and freeze a participant-disjoint split before
reading any validation labels. Keep the restricted raw-RGB DPA collection
outside scope.

## Access boundary

The public paper and SHURA landing page were inspected. The SHURA page states
that repository files, including the README, require login; no user credentials
or personal data were submitted. No dataset file, label, media, checkpoint,
validation label, or sealed audit was opened. No training or evaluation was
performed.

## Sources

- [Official SHURA repository landing page](https://shura.shu.ac.uk/30248/)
- [Peer-reviewed paper and public-data description](https://pmc.ncbi.nlm.nih.gov/articles/PMC9117293/)
- [Dataset repository identifier](https://doi.org/10.17032/shu-180021.16)
- [Provisional quantitative acceptance policy](R0_QUANTITATIVE_ACCEPTANCE_POLICY_20261031.md)
