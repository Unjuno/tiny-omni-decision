# BridgeData V2 demonstration-source follow-up — 2026-11-30

## Decision

Keep the official BridgeData V2 demonstrations as a **review candidate for a
narrow video + robot-state + instruction → recorded-action task**. Do not treat
this source as evidence for audio understanding, successful/optimal behavior,
general Decision quality, or the full Omni target. No model was fitted from this
screen.

This is a more relevant motion-output source than the saturated Perception Test
corpus, but it is not ready for a quality experiment until a session-grouped
subset and validation design are frozen. The complete teleoperated archive is
far larger than the current D: free space; only small indexed samples were
retrieved.

## Why inspect this source

The previous three-arm pilot exhausted its 7,392 unique Perception Test train
rows by its selected checkpoint and then repeated them. It did not provide a
strong motion-action target. BridgeData could supervise the user's proposed
motion branch using an image, proprioceptive state, language instruction, and
the recorded next action. The [official project page](https://rail-berkeley.github.io/bridgedata/)
describes 60,096 trajectories, 24 environments, 13 skills, language
instructions, and a CC BY 4.0 data license. The [official download index](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/)
lists `demos_8_17.zip` at about 411.1 GB and `scripted_6_18.zip` at about 30
GB. The D: drive had about 188.7 GB free at the time of this screen.

The full demo archive supports byte ranges. Its HEAD evidence was:

- URL: `https://rail.eecs.berkeley.edu/datasets/bridge_release/data/demos_8_17.zip`
- Size: `441,422,383,515` bytes
- Last-Modified: `Sun, 20 Aug 2023 18:10:14 GMT`
- ETag: `"66c6d3099b-6035eac6028cc"` (server validator, **not** a verified content hash)
- Range responses: HTTP 206 confirmed

No full archive was fetched. Twelve 1 MiB windows distributed across its ZIP
central directory were inspected; they showed trajectories carrying
`lang.txt`, `obs_dict.pkl`, `policy_out.pkl`, and image files across RSS, ICRA,
BridgeData v1/v2, and FLAP directory families.

## Sample-level checks

For the schema preview, one path-sorted example was extracted from each eligible
central-directory window, while keeping collection sessions distinct. Eleven
sample trajectories were obtained. A restricted NumPy-only unpickler read the
state/action fields; arbitrary pickle globals were rejected. Every sample
passed these structural checks:

- finite 7D robot state and 7D action values;
- strictly increasing timestamps;
- action count exactly one shorter than observation count;
- a fixed-view `images0/im_0.jpg` frame and a non-empty language instruction.

The sampled episodes ranged from 18 to 98 action rows. Instruction styles varied
(`put pear in bowl`, multi-line relative placement requests, and “sweep into
pile”); some `lang.txt` examples include `confidence:` metadata. The
[official raw-to-NumPy converter](https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/data_processing/bridgedata_raw_to_numpy.py)
removes lines containing `confidence` before use. Three of the eleven sampled
images were visually checked; none showed a person. This small visual check
does not establish that the entire archive is free of people.

This is demonstration alignment, not outcome adjudication. The sample does not
prove that each action is successful, optimal, or the only valid action for the
instruction. It also does not measure generalization, input necessity, or
probability calibration.

## Split-integrity finding

The official converter's `process_dc` function shuffles trajectories inside
each dated collection directory, then assigns them to train or validation by a
trajectory ratio. A split produced this way can put trajectories from the same
recording session on both sides. Any project evaluation must instead keep each
complete collection session in one split. Task and environment balance must be
measured after that grouping; the current screen has not established how many
independent sessions support each task.

## Scripted subset is a different and weaker candidate

`scripted_6_18.zip` has an official archive index size of `32,458,128,057`
bytes. Its complete central directory was fetched by HTTP range into the
external screen artifact and hashed as
`fcfd1c026790771447a9ec5a09665a900fa2eeffb57d3120c3fe8cb0b9938cd0`. Parsing
the index found 9,701 `obs_dict.pkl` trajectories across 126 collection
sessions and 18 task directories, with about 33.05 GB of uncompressed entries.
This is 30 fewer trajectory records than the official page's 9,731-rollout
figure. No language files were present. All eleven indexed `collection_metadata.json`
files describe `policy_desc: "human demo"`, despite this being the scripted
archive and the official page describing 9,731 scripted rollouts. The action
and observation samples were finite and aligned, but this provenance
discrepancy remains unresolved. Do not use that subset for language-conditioned
training.

The full metadata evidence and sample hashes are in
[`bridgedata-demo-sample-20261130.json`](../../manifests/pretrained_reuse/bridgedata-demo-sample-20261130.json).
External artifacts are preserved under:

`D:\CodexArtifacts\pretrained-reuse-r2-local\bridge-demo-metadata-sample-20261130-attempt-02`

An earlier `attempt-01` sample parser selected one session repeatedly because
the ZIP contains both a top-level and an inner `raw/` directory. Its output is
preserved but excluded from this evidence. The corrected attempt uses the last
`raw` path segment.

## Next gate

If this source is used later, the task must remain explicit: predict the
recorded next action from the current visual and state history plus the
instruction. Before training, build a new immutable subset manifest from the
official archive using full session IDs; record actual selected bytes, action
coverage, instruction quality, task mix, and unique scene/session counts; then
prove zero session overlap. Compare state-only, video-only, and video+state
controls. A separate next-state loss may be compared against action-only under
the same frozen split. Report it only as narrow robot demonstration prediction,
never as overall Omni or success-rate quality.

Source revision, per-file hashes, exact paths, structural findings, licensing
evidence, and limits are recorded in the machine-readable manifest. No source
weights, frozen corpora, previous runs, or checkpoints were changed.


## Full archive-index and instruction-content audit

The complete ZIP64 central directory was fetched from the pinned official archive
with HTTP byte ranges; the 411 GB archive itself was not downloaded. Its
990,435,354-byte directory has SHA-256
`c087de326addeb27e7565442ea57cefd5118267d529c09720ff9713d5440eb81` and
4,883,915 entries. The pinned compact inventory report and parser are recorded
in the [index audit manifest](../../manifests/pretrained_reuse/bridgedata-demo-index-20261130.json).

The index identifies 50,420 trajectory paths in 2,379 full collection sessions.
Only 43,852 have `lang.txt`; 50,418 have both observation and action pickle
members. There are 43,851 episodes with language, both pickle members, and at
least three indexed frames. The official project page reports 60,096
trajectories, so 9,676 records are not reconciled by this archive inventory.
The index contains a median of 36 frames per trajectory (range 0–120). Its
compressed image members sum to about 182 GB; no frame payloads were read in
this full-index pass.

We fetched only the 43,852 small language members in pinned multi-range
requests (2.11 MB compressed member payload; 512-byte bounded range windows),
then checked ZIP CRC, decompressed length, UTF-8 decoding, and the converter's
confidence-line removal. All 43,852 passed; none normalized to empty. Exact
normalization was NFC, casefold, and collapsed whitespace after removing any
line containing `confidence`.

| Archive family | Indexed trajectories | Language episodes | Sessions with language | Unique normalized instruction texts | Largest exact-text/session component |
| --- | ---: | ---: | ---: | ---: | ---: |
| BridgeData V1 | 13,192 | 13,192 | 815 | 169 | 40 sessions |
| BridgeData V2 | 24,827 | 18,363 | 697 | 11,613 | 627 sessions |
| RSS | 9,162 | 9,162 | 466 | 9,021 | 80 sessions |
| ICRA | 2,294 | 2,190 | 114 | 1,984 | 102 sessions |
| FLAP | 945 | 945 | 120 | 80 | 4 sessions |

Across the full corpus, 22,672 normalized instruction strings occur. There are
1,304 exact strings shared across sessions and 179 shared across archive
families. Building connected components from shared normalized text and full
session identity yields 644 components among the 2,212 sessions that have
non-empty language content; 445 are singleton sessions. The largest component
contains 824 sessions and 20,763 language episodes. A future split must assign
these components intact, or deliberately discard duplicate-text rows after
session assignment and report the dropped count. Row-level random splitting is
not acceptable. BridgeData V2's 627-session component makes a balanced,
source-representative validation split especially difficult if all V2 sessions
are kept intact. BridgeData V1 has high trajectory count but only 169 unique
normalized instruction strings.

Among these source families, RSS is the strongest *candidate* for a first
language-conditioned motion pilot based on indexed instruction diversity and
smaller connected groups: 9,021 unique texts across 466 language-bearing
sessions, with a largest component of 80 sessions. This is only a data-screen
inference; RSS is heavily concentrated in pick/place and sweep path contexts,
and source-specific robot/action semantics still need a broader payload sample.
Do not describe it as a general Decision benchmark. Recorded actions are not
verified success labels. No BridgeData split was frozen, no model was trained,
and no BridgeData validation or audit was opened.

The complete language hash record is preserved externally at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bridge-language-content-audit-20261130-attempt-04`
(SHA-256 `05c77ba6ac809c22360b709d5011b8bffbcc982201d2145d9494584dd715dad1`).
The compact index report is also external. The repository contains its small
summary manifest and the reproducible parsers/tests, not the full index or
language records.

## RSS bounded payload follow-up — 2026-11-30

After the index and instruction-overlap audit, a deterministic RSS-only sample
was selected with seed 17: five trajectories from each of four environments,
all from distinct collection sessions and with distinct normalized instruction
hashes. Only `obs_dict.pkl`, `policy_out.pkl`, `lang.txt`, and the indexed
first/middle/last frame members were fetched from the ETag-pinned archive (6.68
MB compressed, 7.08 MB expanded). No complete videos or archive were downloaded.

All 20 sampled trajectories passed ZIP CRC/size checks, restricted NumPy
unpickling, finite 7D state/action checks, strictly increasing timestamps, and
the expected N observations / N-1 actions alignment. All 60 selected JPEGs
decoded at 640x480. This establishes structural consistency for this sample,
not for every RSS episode or action correctness.

The content review raises a material label question. All 20 raw `lang.txt` files
have two non-empty lines, but `confidence:` is metadata: **15 episodes contain
two task-description lines; five contain one task-description line plus one
confidence line**. The earlier summary counted confidence metadata as a task
line; the counts here are corrected. Some line pairs read as different
object/goal descriptions (for example,
“orange … green cloth” versus “orange inside of pot … green cloth”; another
asks to put a container on a violet cloth while the second says sushi on blue
cloth). The pinned converter preserves the non-confidence lines as a language
list while pairing them with the same trajectory's action sequence. The source
code does not establish which line is authoritative or whether both are valid
paraphrases for one action. Therefore the sample is a structural pass but a
semantic-review hold: **do not concatenate both lines into one prompt or begin
supervised action fitting until their meaning and action alignment are
resolved**. This is direct evidence that data semantics, not just model size,
need to be checked before the proposed shared-latent motion branch.

The audit used 20 sessions/20 normalized instruction hashes, so this small
sample has no within-sample session or exact normalized-text collision. It does
not yet establish zero overlap against future train/validation/audit splits,
visual grounding, success labels, or cross-source identity. No split was frozen,
no model was trained, and no validation or sealed audit was opened. The complete
per-episode hashes, decoded metadata, paths, and sample plan are preserved
outside Git under `D:\CodexArtifacts\pretrained-reuse-r2-local\bridge-rss-payload-audit-20261130-attempt-01`;
the compact record is in the [RSS payload audit manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).

We screened first/middle/last frames for all 20 selected episodes, then reviewed
one text-image mismatch example in detail. This qualitative screen is not a
dataset-wide error estimate. For `rss-005`, the first sampled frame shows sushi beside a purple cloth and the last
sampled frame shows it on that cloth. Yet the two text lines say “container on violet cloth” and “sushi on blue cloth.” The first is close to
the visual/action outcome; the second conflicts on the object/color wording.
Another pair (“orange … green cloth” / “orange inside of pot … green cloth”)
may be compatible paraphrases. This one reviewed episode illustrates why line
roles and grounding need resolution; it is not an archive-wide mismatch rate.

The second deterministic sample used seed 29 and eight episodes per environment
(32 total); the requested 20 per environment failed closed because
`tabletop_dark_wood` has only eight independent collection sessions despite 100
eligible episode rows. Across RSS, eligible episode/session counts by
environment are 100/8 (`tabletop_dark_wood`), 4,986/300 (`toykitchen2`),
2,238/114 (`toykitchen6`), and 1,837/44 (`toykitchen7`). The source is therefore
strongly imbalanced in independent session coverage. The second sample passed
structural checks for 32 trajectories and 96 images. It shares nine sessions
with the first sample but no normalized instruction hashes; the combined screen
covers 43 distinct sessions and 52 distinct instruction hashes.

After screening first/middle/last images for all 52 episodes, four line-pair
mismatch examples were flagged: first sample `rss-005`, second sample
`rss-008`, `rss-013`, and `rss-029`. In `rss-008`, the cloth is moved to the
upper-left area, while one of the two task descriptions says to put it on a
spoon. In `rss-013`, the red pear/beet-like object ends to the right of the pot,
while the other line says to place it at the left edge. In `rss-029`, the pot
ends at the left edge, while the other line says the front edge. The first
sample `rss-005` shows sushi placed on a purple cloth, while one line calls the
cloth blue. These are qualitative flags from sparse sampled frames; we do not
count them as a dataset-wide error rate or success/failure labels. They show
that the multiple language entries cannot be blindly concatenated or assumed
equivalent. The [official project page](https://rail-berkeley.github.io/bridgedata/)
describes one natural-language instruction per trajectory. The [pinned
converter](https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/data_processing/bridgedata_raw_to_numpy.py)
preserves every non-confidence `lang.txt` line as a list. The [pinned downstream
loader](https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/jaxrl_m/data/bridge_dataset.py#L382)
uniformly samples one list entry when language conditioning is enabled, then
broadcasts that instruction across the trajectory. Thus the intended operational
role is alternative task instructions, but the loader does not verify that each
candidate matches the recorded actions. The four visually flagged examples are
consistent with that unverified-alternative risk; they do not establish an
archive-wide error rate.

Per-episode candidate text, sampled frame numbers, and the four qualitative
flags are captured in the external
`manual-language-screen.json` (SHA-256
`03503633861fe9f7418a0d765f202728b3d45f65badda799fdca7acf931cd4c1`). It is a
review trace, not an adjudicated label set. The external attempt-02 result,
hashes, session overlap, and environment counts are summarized in the [RSS
payload audit manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).

## Third bounded sample — 2026-11-30

A third sample used seed 43 and selected eight trajectories per RSS environment
(32 total). All 32 had distinct collection sessions and normalized instruction
hashes within the sample. The sample passed CRC, restricted-pickle structure,
finite 7D state/action, timestamp, observation/action alignment, and 96/96
selected-image decode checks. It overlaps earlier samples (10 sessions with
attempt 01 and 12 with attempt 02), so the 84 sampled episode selections are
not 84 independent episodes.

The sample contains 27 episodes with two non-confidence instruction lines and
five with one task line plus confidence metadata. Visual/text screening flagged
four pairs for adjudication because candidate lines name materially different
objects or actions: `rss-009` (towel vs. kadai), `rss-011` (spoon vs. green
spatula), `rss-025` (pan vs. pot), and `rss-028` (spatula vs. spoon). Sparse
first/middle/last frames cannot prove which instruction matches the complete
action sequence. These are possible annotation conflicts, not confirmed label
errors or a prevalence estimate. The external review sheets and payload hashes
are recorded in the [sample manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).

### Full-frame follow-up for four flagged examples

To resolve whether the four flagged pairs were only lexical variation, all
156 indexed `images0` frames were fetched and CRC/decode checked for those four
preselected trajectories (49, 41, 32, and 34 frames). A one-person qualitative
review found moderate visual evidence in `rss-009` that the towel stays put
while the kadai moves; the other candidate better matches the visible action.
`rss-025` was initially assessed as a conflict from sparse frames, but the full
sequence shows the pan starts on the blue cloth and is moved left of the spoon,
so both candidate phrasings are plausibly compatible. This corrects the earlier
assessment. `rss-011` and `rss-028` remain ambiguous, including possible utensil
aliases. The exact observations and limits are in the external
`language-review.json`; raw frames and hashes remain outside Git. This targeted
follow-up cannot estimate prevalence, replace independent annotation, or prove
task success.

### Full-frame follow-up for the earlier four flags

The four examples flagged in the earlier sparse-frame review were also
checked using every indexed frame (159 images total). `attempt-02/rss-008`
shows the green cloth moved toward the upper-left while the red spoon stays at
the front, supporting the towel-to-upper-left instruction and conflicting with
the “cloth on red spoon” alternative. `attempt-02/rss-013` shows a red
pepper/beet-like object moved from inside a pan to the counter on the pan's
right, supporting that candidate and conflicting with the other line's
left-edge destination. `attempt-01/rss-005` remains ambiguous on object/color
wording, and `attempt-02/rss-029` may describe the same front-left placement as
“front edge” versus “left edge.” The one-person review and hashes are in the
external follow-up manifest. This targeted set was selected because it was
already suspicious; it is not an error-rate sample or independent adjudication.

Across both targeted full-frame follow-ups, three of eight preselected cases
show moderate visual evidence of a candidate instruction/trajectory mismatch;
the other five are unresolved or plausibly compatible. This count must not be
extrapolated to the RSS archive.

### Full-frame screen of the seed-43 sample

All 1,214 indexed frames were also fetched and decoded for the full seed-43
sample: eight episodes from each environment, each with a distinct session.
Five evenly spaced temporal points per trajectory were reviewed alongside both
task lines. The screen flagged `rss-009`: the towel remains stationary while
the kadai is moved, so the towel instruction conflicts with the visible action.
Of the 27 two-task-line records, the other 26 were **not individually
adjudicated**; unflagged here does not mean verified clean. Five sampled
episodes had only one task line after excluding confidence metadata. The
one-person screen and all frame hashes are recorded externally in the
[manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).
This stratified diagnostic is not a prevalence estimate or action-success
evaluation.

The practical data gate remains per-line pairing review with session grouping.
Do not concatenate candidate lines or sample one at random for supervised
action fitting until that pairing is resolved.

### RSS language-line census — 2026-11-30

To determine whether a one-line-only filter would provide broad coverage, a
new CPU/HTTP-range audit profiled every RSS `lang.txt` member without reading
images or pickles. The pinned census found 9,162 language records across 466
sessions: 1,916 have one task-description line and 7,246 have two; 1,602 also
contain confidence metadata. The indexed task-eligible set requires language,
observation and action pickles, plus at least three frames. One `toykitchen2`
record fails only the frame-count criterion, leaving 9,161 eligible records:
1,916 single-line and 7,245 two-line.

All 1,916 single-task-line records are in `toykitchen6`. The other three
environments have two task lines on every record; `toykitchen6` has 322 such
records in addition to its 1,916 single-line records. Therefore, simply
discarding all multi-line entries would reduce coverage to one environment and
roughly 21% of eligible episodes. Conversely, training on both lines or
randomly selecting a line assumes they are equivalent, which the targeted
full-frame reviews do not support for every examined case. This census measures
text structure, not semantic correctness. The reproducible script,
per-episode line-count/hash trace, summary hashes, and eligibility counts are in
the [machine-readable manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).

The data decision is therefore not “keep only one-line rows” or “use all lines
as-is.” Before any action fit, create an adjudicated subset by pairing each
candidate instruction to its trajectory, retaining the whole recording session
in one split, and report how many sessions and environments survive. If that
review is too costly, prefer another source with unambiguous action labels over
scaling this unverified corpus.

### Single-line cohort screen

To see whether the apparent multi-line pairing issue could be avoided without
discarding the rest of the corpus blindly, a deterministic 32-record sample was
drawn from the one-task-line cohort, unique by session and normalized
instruction. The pinned source yielded 32/32 structurally valid trajectories
and 1,058/1,058 fetched frames passed ZIP CRC and JPEG decode checks. The sample
is entirely from `toykitchen6`; this reflects the full census, where all 1,916
single-task-line records are in that environment. It cannot establish
cross-environment generalization.

A one-person visual screen reviewed five evenly spaced frames per trajectory.
Six rows (`solo-000`, `solo-018`, `solo-022`, `solo-024`, `solo-027`, and
`solo-030`) were selected for full-timeline follow-up. Reviewing every indexed
frame then found two possible instruction/trajectory mismatches
(`solo-022`, `solo-024`), one unresolved target-location case (`solo-018`), and
three plausibly compatible trajectories. This remains one-person qualitative
review; it is not independent annotation, an action-success label, or an
archive-wide error-rate estimate. The other 26 samples were not adjudicated.
The external payload audit,
sample plan, sparse and full-timeline review records, and contact-sheet hashes are in the
[machine-readable manifest](../../manifests/pretrained_reuse/bridgedata-rss-payload-audit-20261130.json).

This result reinforces the data gate: a one-line filter avoids choosing among
multiple candidate instructions, but narrows the source to one environment and
does not guarantee successful execution. Before supervised action fitting,
pair each instruction to a full trajectory and add explicit task-success
labels or a defensible completion rule. Keep the session as the split unit.

Across the three draws, 61 distinct collection sessions were screened from 84
episode selections. The overlap means these draws are not independent. The
repeated multiple-line instruction issue is enough to keep RSS supervised
fitting on hold pending per-line adjudication against full trajectories and a
session-grouped split. No model was trained; no validation or sealed audit was
opened.
