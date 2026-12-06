# MAVD traffic AV result and data-quality reconciliation — 2026-12-07

## Decision

`EXPLORATORY_RESULT; NOT_ADMITTED_FOR_PRODUCT_QUALITY_SELECTION`. Existing
local artifacts contain a frozen-feature audio/video classification study
that was not represented in the tracked R2 data-first record. This note
records that result and its data limitations so it is not mistaken for a
clean, blind, or product-level benchmark. It does not authorize another fit,
replay, or selection on these clips.

The observed joint accuracy is 85.79%, but the task has highly uneven positive
support, weak class-level co-occurrence labels, only four physical sites, and
poor calibration. In particular, the selected joint model has zero recall for
truck despite 95.74% accuracy on that candidate. The result is evidence about
this narrow exploratory corpus, not evidence for broad AV Decision quality.

## Source and task contract

- Source: MAVD-traffic, DOI `10.5281/zenodo.4741232`, release `0.1.0`.
- The saved download manifest records `CC BY 4.0`; the earlier [PR #17
  source screen](https://github.com/Unjuno/tiny-omni-decision/pull/17) still
  governs admission: train/validation annotations share parent-session
  prefixes, and Urbansas locations are not established as disjoint from the
  publisher's test or unpublished content.
- The existing task label is whether a candidate vehicle class is present in
  both audio and video somewhere in the same clip. It does not establish that
  the sound and visible vehicle are the same physical instance.
- The four-site leave-one-site-out run is a development diagnostic, not a
  sealed or blind evaluation. Do not tune on it or reuse it as fresh validation.

The corpus used for the saved readout contains 540 unique clips and 2,160
clip/class decisions (car, bus, motorbike, truck). Positive counts are 350,
96, 60, and 18, respectively. The source audit found 126 of 663 selected
audio class annotations (19.00%) to be non-identifiable under the recorded
metadata. Site support is also weak for rare classes: the largest site
contributes 76.7% of motorbike positives; truck positives occur in only three
sites and number 18 overall.

## Existing frozen-feature experiment

This section summarizes already-saved outputs; no model or media was opened
for a new evaluation in this reconciliation.

- Audio encoder: `MIT/ast-finetuned-audioset-10-10-0.4593` at revision
  `f826b80d28226b62986cc218e5cec390b1096902`; 86,594,063 parameters.
- Video encoder: `facebook/dinov2-small` at revision
  `ed25f3a31f01632728cabb09d1542f84ab7b0056`; 22,056,576 parameters.
- Both encoders were frozen. Joint readout: 151,619 trainable parameters.
- Seed 17, 100 epochs, batch size 128, learning rate `1e-3`, weight decay
  `1e-3`; fixed final epoch 100, no held-out checkpoint selection.
- Outer split: frozen leave-one-physical-site-out four-fold CV. The saved run
  records 113.86 seconds elapsed on CUDA for the readout experiment. Feature
  extraction used CUDA, PyAV 18.1.0, and peaked at 845,432,832 allocated bytes.

Metrics recomputed from the saved out-of-fold predictions, with the existing
0.5 probability threshold and 15-bin ECE:

| Condition | Accuracy | Balanced accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Joint readout | 0.8579 | 0.7966 | 1.0359 | 0.1377 | 0.1367 |
| Audio-only | 0.8222 | 0.7387 | 1.3049 | 0.1739 | 0.1737 |
| Video-only | 0.6875 | 0.6549 | 1.2236 | 0.2491 | 0.2278 |
| Joint, audio shuffled | 0.7903 | 0.7059 | 1.6224 | 0.2037 | 0.2035 |
| Joint, video shuffled | 0.8421 | 0.7777 | 1.1358 | 0.1528 | 0.1534 |
| Fixed 50:50 mean of unimodal probabilities | 0.8222 | 0.7451 | 0.5359 | 0.1464 | 0.1029 |

The joint model is sensitive to audio shuffling, while the effect of video
shuffling is smaller. These controls do not establish instance-level AV
grounding because the target itself only encodes class co-occurrence. The
50:50 probability mean has lower NLL/ECE than the joint readout on these same
development predictions, but it remains miscalibrated and is not an
independent confirmation.

Per-class joint recall exposes the imbalance hidden by overall accuracy:

| Candidate | Positives / 540 | Joint recall | Joint accuracy |
|---|---:|---:|---:|
| Car | 350 | 0.8429 | 0.7426 |
| Bus | 96 | 0.5000 | 0.8722 |
| Motorbike | 60 | 0.2000 | 0.8593 |
| Truck | 18 | 0.0000 | 0.9574 |

## Data-quality conclusion and next gate

Do not repeat this fit or add fusion capacity to compensate for the target
quality. Before any further AV experiment, the source would need:

1. event-level labels linking an audible source to the same visible instance,
   not merely class presence within one clip;
2. verified parent-session/source identities and a split disjoint across those
   identities, including reconciliation against official test/unpublished
   content;
3. enough positive examples for every class across independent groups;
4. a predeclared task and full-population scoring that retains ambiguous cases
   as unresolved rather than relabeling or silently dropping them.

Until those gates are met, prioritize finding or constructing a better
grounded dataset. Keep the existing outputs as historical exploratory evidence;
do not treat their 85.79% accuracy as a quality target met.

## Local evidence and hashes

All paths below are external artifacts under
`C:\CodexArtifacts\pretrained-reuse-r2-local\`; no weights, media, or
prediction files were added to Git.

| Artifact | SHA-256 |
|---|---|
| `mavd-source-preflight-20261201-attempt-01/annotations_train.zip` | `7ec998fb8c579cbf22be51f36e699396eafe1f4671b53b09c6b5ee226463d761` |
| `mavd-source-preflight-20261201-attempt-01/annotations_validate.zip` | `89120b4386685995a9295671b86cdb1788b6005bd0b6b3cfb40cf6249adf41c5` |
| `mavd-media-20261201-attempt-01/download-manifest.json` | `a82adbb38a7d9cd7d59d356970979f9412868333f0ad5e9be093541c2d283e1a` |
| `mavd-frozen-features-20261201-attempt-02/feature-manifest.json` | `b9f7ba6df87df27be7a3f43b8ddcaf39fdae923e7f85bea52b28b70b82c17dc8` |
| `mavd-frozen-features-20261201-attempt-02/frozen_features.npz` | `10a1ec198e02af308bf7e4673efc658fcf4ae5862a1fbd241c58bb4897520064` |
| `mavd-av-shared-latent-fit-20261201-attempt-02/summary.json` | `71df79eb102d5b07881d1349d2bd736d3dd6b434ee62aed1e8bd7712eeba38ce` |
| `mavd-av-shared-latent-fit-20261201-attempt-02/predictions.jsonl` | `6bab6e27e37e6bb3a1c6aec83f087961b526db9934c15b48150907fade497718` |
| `mavd-av-probability-ensemble-20261201-attempt-02/summary.json` | `04b48a98ad75f02374e4fe4e1e9c109247853643dc1dec569e32fbdc40e7fc4e` |
| `mavd-av-probability-ensemble-20261201-attempt-02/ensemble-predictions.jsonl` | `8de07aaaf9fd8fcf5ff8e9e75ae6a585bffec78104d468be3ea0299ebbb80dc6` |
| `mavd-temporal-audit-20261201-attempt-01/audit.json` | `52065f7e9e8488470a1fae15484a704134745914fcfdf5b40100776a57e65361` |
| `mavd-site-support-audit-20261206-attempt-01/result.json` | `dd6b963268d35d95bc38814d47ad8ee3fa989f5eec2ade3477ec45fff3fcc427` |

The site-support audit itself was read-only: no media/model load, training, or
GPU use. The historical frozen-feature training and feature extraction are
reported from their run metadata, not repeated here.
