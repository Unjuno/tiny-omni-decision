# Snapshot Serengeti frozen-feature cross-attention Path A

## Result and scope

Completed on 2026-12-06 as an exploratory, image-plus-English-text Decision
pilot. It compares single-task and joint-task readouts over the same frozen
features and internal development questions. The joint arm did not show a
clear paired improvement over either single-task arm. All arms show development
overfit after their selected epoch. No result promotes a product Teacher or
supports a general-purpose 95–98% accuracy claim.

This is not a video-temporal, audio, sensor, or four-modality evaluation. Each
capture event contributes its available still images, whose spatial tokens are
averaged; this removes temporal order.

## Data provenance and quality limits

The frozen cohort uses publisher train sites only: 143 fit sites and 36
internal development sites, seed 17. It contains 2,030 fit events / 5,300
unique images and 1,990 development events / 5,106 unique images. The splits
have zero site, event, or media identity overlap; all images belonging to an
event stay together. Each fold has 2,048 balanced binary presence questions
and 992 auxiliary 12-option count questions over eight species. The cohort
file SHA-256 is
`b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f`.

Data quality is a material limitation, not a footnote. Presence labels come
from publisher crowd consensus; we did not independently relabel the selected
images. A “no” means the species is absent from that event-level consensus,
not that a human verified every image. Counts are retained only when Dryad and
LILA bins agree, but the two files are not independent ground truth. The count
distribution is skewed and count performance is only an auxiliary signal.
Human-tagged events are excluded. The bottom 12% is black-masked to reduce
camera/time overlays, which may also hide animals near image edges. Quality
and difficulty vary with visibility, blur, occlusion, night lighting, and
empty events. The development fold is a site-held-out subset of the publisher
training sites, not a blind external test, and it was used for checkpoint
selection. Exact/near overlap between DINOv2 LVD-142M pretraining and Snapshot
Serengeti is **UNKNOWN**.

These facts prevent attributing the measured errors to model capacity alone.
No claim is made that the cohort is a high-quality gold-standard benchmark.

### Fit-cohort expert-label overlap check

To quantify how much label-quality evidence exists for the actual selected
cohort, the pinned fit event IDs were joined against the already-public expert
table and publisher consensus. Only fit event IDs were retained for analysis;
no internal development labels, publisher validation labels, model predictions,
or media were used. Of 2,030 fit events, only 18 had an expert record. One was
marked impossible. The remaining 17 had exact event-level species-set agreement
on 15 events (88.2%); among 16 shared species/event count pairs, 12 exact count
bins agreed (75.0%). The Wilson interval for 15/17 is 65.7–96.7%, and is shown
only to illustrate the uncertainty at this tiny sample size. Because expert
coverage is sparse and the cohort was selected for balanced task questions,
these fractions are not representative quality estimates. They do show that
consensus labels in the fitted subset are not uniformly identical to expert
records. The disagreements need image-level adjudication before drawing a
label-noise conclusion. The read-only audit is reproducible with
[`audit_snapshot_serengeti_fit_cohort_expert_overlap.py`](../../scripts/pretrained_reuse/audit_snapshot_serengeti_fit_cohort_expert_overlap.py);
its [receipt](../../manifests/pretrained_reuse/snapshot-serengeti-fit-cohort-expert-overlap-20261206.json)
pins all three input hashes.

### Fit/development spatial proximity

The fit and development sites are distinct and all 179 belong to the
publisher's TRAIN sites. Using only the source-provided projected site
coordinates (not class labels), the nearest fit-site centroid is 1.206 km from
a development site; 2/36 development sites are within 1.5 km and 11/36 are
within 2 km. Across all 143×36 fit/development site pairs, 13 are within 2 km.
Two sites have multiple recorded coordinates; the maximum within-site spread
is 188 m. This rules out exact site overlap and finds no centroid pair within
1 km, but the 2-km proximity means similar habitat or local conditions could
still transfer across the split. Centroid distance cannot establish camera
view, habitat, or ecological independence. The audit used only fit/development
site IDs and coordinates, not publisher-validation sites or labels; see the
[reproducible script](../../scripts/pretrained_reuse/audit_snapshot_serengeti_fit_development_spatial_proximity.py)
and [receipt](../../manifests/pretrained_reuse/snapshot-serengeti-fit-development-spatial-proximity-20261206.json).

### Saved prediction errors versus annotation support

The saved single-task and joint development predictions were joined to the
frozen consensus support fields without loading media or changing weights. The
query IDs and prediction-file hashes were checked against the frozen cohort.
Overall accuracy/NLL/Brier/ECE reproduce the original evaluator; grouped ECE
uses the same 15 confidence bins. These are still checkpoint-selection
development metrics, not independent validation.

For positive presence queries, lower target-species vote support coincides
with lower accuracy in both arms: in presence-only, `<10` votes gives 63.2%
(n=68), `10–14` gives 87.0% (n=653), and `15+` gives 89.4% (n=303). The joint
arm is 79.4%, 84.5%, and 88.1% in those same groups. This is consistent with
weakly supported positive labels being harder, but species mix, site, and image
visibility are confounded with vote support.

For count queries, accuracy does not rise with vote support: count-only is
73.8% for `<10` votes (n=65), 61.8% for `10–14` (n=629), and 60.1% for `15+`
(n=298). The small low-vote group and differing species/count-bin composition
make this non-causal; more votes are not equivalent to a correct count.
Count-only accuracy is also 72.1% for events with 1–2 images (n=190) versus
59.7% for 3-image events (n=802). That counterintuitive result calls for
stratifying by species and count bin plus actual visual visibility; it does
not show that fewer images help. Presence accuracy changes little between
1–2 and 3-image events. For negative presence questions there is no
species-specific vote count, so event classification count is only an
annotation-effort proxy and cannot establish confidence in an absence label.

This diagnostic narrows the data question: sparse positive-species votes are
associated with harder presence decisions, while the count and image-count
patterns are dominated or obscured by task composition. It does not isolate
label noise from image difficulty. Full grouped Accuracy/NLL/Brier/ECE, counts,
and hashes are in the [diagnostic receipt](../../manifests/pretrained_reuse/snapshot-serengeti-development-error-support-20261206.json);
the [script](../../scripts/pretrained_reuse/diagnose_snapshot_serengeti_development_error_support.py)
reuses only fixed predictions and the existing development metadata.

#### Species, site, and count-bin breakdown

The 12-way count target itself is strongly imbalanced in both folds. Fit counts
for bins `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11–50, 51+` are
`585, 150, 70, 41, 31, 16, 15, 10, 6, 4, 61, 3`; development counts are
`581, 146, 67, 50, 39, 16, 8, 6, 6, 7, 66, 0`. The scarcity of bins 6–10 and
51+ therefore exists in training data, not only in this development subset.

The count-only readout predicts bin `1` for 666/992 queries and never predicts
bins 6–10 or 51+. Its accuracy is 90.2% on bin 1 (581 cases), 16.4% on bin 2
(146), 32.8% on bin 3 (67), and 4.0% on bin 4 (50); it gets none of the 82
development examples in bins 5–10 correct. Joint predicts bin `1` 656 times,
never predicts bins 5–10 or 51+, and also gets none of those 82 cases right.
This is direct evidence that the current task/data/loss combination does not
cover the count tail adequately. It does not distinguish missing examples,
label disagreement, categorical-option difficulty, or model limitations.

Species also matters: count-only Accuracy ranges from 35.5% on zebra (121
queries) to 83.6% on giraffe (128); the joint arm has the same weak zebra and
wildebeest pattern. Across 36 development sites, raw site accuracies range
from 35.3–83.3% for count-only (14–46 queries per site) and 64.6–90.2% for
presence-only (42–77 queries). These small, compositionally different site
groups are descriptive, not stable site rankings. The result supports auditing
count-bin coverage and species/site composition before changing architecture.

#### How much eligible training data did the pilot use?

A separate train-only coverage audit compared the frozen fit cohort with the
existing publisher-train metadata support screen. The cohort contains 2,030 of
227,538 eligible events (0.89%) and 992 count queries out of 184,069
cross-file-agreed species/event rows for its selected eight species (0.54%).
The source screen has 47 species, while this pilot intentionally selects eight.
These are metadata coverage ratios; they do not verify that every image is
downloadable or prove that increasing coverage improves accuracy.

The count-bin comparison was done within each selected species because the
cohort balances species rather than mirroring source frequencies. Across the
eight species, the unweighted mean share of bins 5–10 is 8.35% in selected fit
queries versus 10.94% among eligible cross-file-agreed train rows; every
selected species is below its corresponding source share. This makes the pilot
sampling limitation measurable. It does not show that the source itself lacks
these examples: the train metadata contains 28,795 such rows for the selected
species, compared with 82 in this fit cohort. Source agreement remains a
cross-file check, not independent ground truth.

The next data-focused experiment should expand training examples from the
already screened publisher-train sites, stratify count coverage within species,
and keep the current development IDs/site groups fixed. It should first verify
media availability, preserve event-level grouping, and record realized counts
before model fitting. Do not use this selection-fold diagnostic as a blind
quality result. See the [fit coverage receipt](../../manifests/pretrained_reuse/snapshot-serengeti-fit-cohort-coverage-20261206.json)
and [audit script](../../scripts/pretrained_reuse/audit_snapshot_serengeti_fit_coverage.py).

## Model and fixed protocol

- Image encoder: `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`,
  22,056,576 frozen parameters; weight SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- Text encoder: `sentence-transformers/paraphrase-MiniLM-L3-v2@4ca70771034acceecb2e72475f72050fcdde4ddc`,
  17,389,824 frozen parameters; weight SHA-256
  `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`.
- For each event, process all images with the pinned DINO processor after
  masking the bottom 12%, then average each of 257 spatial tokens across the
  event images. Cache shape is `[257, 384]`, fp16. Raw JPEGs are streamed in
  memory and none are saved to the feature output.
- Fixed English question/candidate text embeddings; no prompt search.
- Readout: shared width-128 image-to-option cross-attention, four heads, and
  separate presence/count heads; 231,682 trainable parameters. Best checkpoint
  is 933,440 bytes.
- Seed 17, 24 epochs, AdamW `lr=1e-3`, `weight_decay=1e-4`; batch size 32 for
  presence and 16 for count. Joint loss is the equal mean of the two task CE
  losses per update. The joint sampler cycles the shorter count batches; the
  realized extra query occurrences are recorded in the run artifact.
- Select earliest strict minimum of mean task macro-species validation NLL.
  Preserve best and final weights separately. Training CE is an epoch-aggregated
  rolling metric, not a fixed-example generalization-gap estimate.

## Measured validation results

All numbers below use the same 36 development sites and fixed questions. The
development split also selected the checkpoints, so these are exploratory
selection-set scores.

| Arm / selected epoch | Task | N | Accuracy | NLL | Brier | ECE | Macro-species Accuracy / NLL / Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---|
| Presence-only / 6 | Presence | 2,048 | 0.8032 | 0.4287 | 0.2772 | 0.0346 | 0.8032 / 0.4287 / 0.2772 / 0.0772 |
| Count-only / 15 | Count | 992 | 0.6210 | 1.1265 | 0.4916 | 0.0463 | 0.6182 / 1.1352 / 0.4948 / 0.1007 |
| Joint / 13 | Presence | 2,048 | 0.7910 | 0.4407 | 0.2837 | 0.0205 | 0.7910 / 0.4407 / 0.2837 / 0.0649 |
| Joint / 13 | Count | 992 | 0.6401 | 1.1059 | 0.4785 | 0.0407 | 0.6371 / 1.1148 / 0.4818 / 0.0927 |

Presence-only balanced-prior baseline is 0.5000 accuracy / 0.6931 NLL /
0.5000 Brier / 0.0000 ECE. Count fit-prior baseline is 0.5817 accuracy /
1.4145 NLL / 0.5952 Brier / 0.0450 ECE; macro-species accuracy 0.5774 and
NLL 1.4244. Thus readouts beat these simple baselines on the internal split,
but the baselines do not correct label uncertainty or pretraining overlap.

The weakest presence species in the selected single-task arm is zebra
(0.7344 accuracy); count is particularly weak on wildebeest (0.4915) and zebra
(0.3554). Per-species accuracy/NLL/Brier/ECE for every arm are stored in
`results.json` and this report’s machine-readable manifest.

## Shared-task comparison and overfit

Paired site bootstrap used 2,000 resamples of the 36 development sites, seed
17, with paired differences defined as joint minus single-task. Presence:
accuracy difference −1.19 percentage points, 95% interval [−2.89, +0.57];
NLL difference +0.0118, interval [−0.0127, +0.0361]. Count: accuracy
difference +1.90 points, interval [−0.44, +4.23]; NLL difference −0.0201,
interval [−0.0591, +0.0137]. Each interval includes zero. The development set
was used for model selection, so bootstrap intervals are diagnostic, not blind
confirmation. Joint training modestly improves the count point estimates but
does not establish a reliable gain; presence point estimates decline while
ECE improves.

Overfitting is visible in every arm. Presence-only training CE falls from
about 0.396 at selected epoch 6 to 0.149 at epoch 24, while validation NLL
rises from 0.4287 to about 0.5208. Count-only validation NLL is best at epoch
15 (1.1352) and rises to about 1.2868 at epoch 24 as training CE continues
down to about 0.736. Joint selected at epoch 13 (selector 0.7778); by epoch
24 training CE falls to 0.259/0.788 for presence/count while validation
macro-species NLL rises to about 0.5029/1.3155. Do not interpret the rolling
training CE as a fixed-holdout gap.

## Execution and integrity

- Source commit: `b3bf1ce42fc3b0b21c7d50ba350195e0e8984873`.
- Effective run config: `config.json`, SHA-256
  `5a6031f1cfd187a4e289ac9403eec8d61fde5f6c44ee1c87c65da5d94140ea40`.
- Feature manifest SHA-256:
  `ffced0ed1dd4bf07c5c4dd4ac34c78eab2145b1532261517e97697f3686b7c47`.
- Full frozen event-feature extraction completed for 4,020 events and 10,406
  unique image paths; 7,645,642,329 bytes streamed, 793,966,080 feature bytes.
  Feature verification checked hashes, shapes, dtype and finiteness. Extraction
  used bounded batched requests and resumed the same attempt after a remote
  connection reset; no event was silently skipped.
- Training ran on an NVIDIA RTX 3080 Laptop 16 GB, CUDA 12.4, Python 3.11.9,
  PyTorch 2.6.0+cu124, Transformers 5.6.2. It ran from 12:43:57.664 to
  12:46:09.521 +09:00 (about 132 seconds), no cloud compute or cost. Extraction
  was also local. The full configuration, per-example predictions, all
  histories, initial/best/final weights, and their SHA-256 hashes are captured
  by `snapshot-serengeti-cross-attention-patha-20261206.json`.
- Publisher validation labels and sealed audit were not loaded. Legacy datasets,
  Teacher artifacts, and unrelated runs were not modified.

## Conclusion and next data work

This run confirms that the frozen-feature Path A code can fit and evaluate a
small image/text Decision readout on the selected Snapshot cohort. It does not
show that cross-attention is clearly better than task-specific readouts, and
all arms overfit this modest development split. The result is **not** evidence
that more model capacity is the main bottleneck. Label reliability, visibility,
site/species coverage, and DINO pretraining overlap remain unresolved.

Before expanding the architecture or claiming broader quality, improve the
data evidence: independently audit a stratified sample of difficult and easy
events; quantify consensus uncertainty and empty/occluded/night subsets; check
site and geographic-neighbor separation; and seek a source/checkpoint pair
with auditable pretraining non-overlap. Keep those data-quality checks separate
from tuning on this already-used development fold. The fit-cohort expert join
is too small to replace that adjudication, and site-held-out does not guarantee
habitat-held-out at a 2-km scale. Audio, temporal video, and sensor pathways
remain untested; the broader Pretrained World Representation Reuse goal
remains open.
