# ObjectFolder source/task screen — 2026-12-07

## Disposition

`PROMISING_MULTISENSORY_TASK_SHAPE; NOT_ADMITTED_FOR_PRODUCT_FIT`.

ObjectFolder-Real contains co-recorded impact audio, impact video, contact
location and measured contact-force traces. This is unusually close to a
physical multisensory task with distinct output targets. It is not admitted
for product-directed fitting: the official Real download page does not state
the applicable data-use license, there are only 100 listed physical objects
(at most 100 object-held-out groups before collapsing near-duplicate object
families), and the first audio/tactile archives do not fit a safe local
extraction plan. No dataset archive, media, labels, model, or checkpoint was
downloaded or opened; no training or GPU use occurred.

## Official task and data evidence

The Stanford Vision and Learning Lab's [ObjectFolder-Real download page](https://objectfolder.stanford.edu/objectfolder-real-download.html)
states that the release contains 100 household objects. For each object it
describes 30–50 six-second impact recordings, each paired with the impact
video, striking-location coordinates, and a ground-truth contact-force
profile. Tactile readings are collected at corresponding surface points, but
are separate contact recordings with gel-deformation video and two views of
the contact process; they are not the same physical impact event. The same
page lists the 100 objects and their names/materials.

The official page lists archive endpoints for the first ten objects. A
read-only HTTP `HEAD` inspection reported:

| Official archive | Content-Length | Implication |
| --- | ---: | --- |
| Acoustic `audio_data_1_10.tar.gz` | 36,367,088,523 bytes | Fits compressed on D: but leaves only about 6.66 GiB before extraction/features; expansion size is unknown |
| Tactile `tactile_data_1_10.tar.gz` | 44,625,518,714 bytes | Exceeds current D: free space by itself |
| Turntable video `videos_1_100.tar.gz` | 1,152,282,673 bytes | Fits on D: but lacks the impact audio/force targets needed for a joint task |

At the recorded check, C: had about 1.46 GiB free and D: about 40.52 GiB. C:
was below its 2 GiB reserve, and the tactile archive alone exceeds free D:
space. The acoustic archive could fit compressed on D: but an extraction and
feature-storage budget cannot be established without archive contents. The
archive sizes are HTTP metadata, not downloaded payloads. A full archive-size
inventory was not obtained.

## Rights and task limits

- The Real download page specifies the data modalities and URLs but provides
  no explicit license for the measured Real recordings in the inspected text.
  Do not infer a license from the separate ObjectFolder 2.0 page.
- The maximum independent group count is 100 object IDs, and the list contains
  repeated object families and size/material variants. A family-held-out
  count would be lower and must be established from metadata before any use.
- The contact-force profile is a physically measured target, while strike
  location is another known target. A useful task could predict force
  characteristics from synchronized impact audio/video and compare each
  unimodal input with the joint input. The current source page does not define
  a calibrated supplied-option Decision benchmark or independent human
  correctness labels.
- The turntable video, impact video, audio, and tactile recordings have
  different alignment relationships. Treating all streams as one synchronized
  event would be incorrect.

## ObjectFolder 2.0 follow-up candidate

The separate [ObjectFolder 2.0 page](https://www.objectfolder.org/objectfolder2-0-download)
describes 1,000 implicit multisensory object representations, with VisionNet,
AudioNet, and TouchNet components, and says objects 1–100 are the same as
ObjectFolder 1.0. It states CC BY 4.0 for ObjectFolder 2.0, but also directs
users to the original licenses for meshes sourced from ABO, 3D Model Haven,
YCB, and Google Scanned Objects. This does not establish per-asset permission
for the trained model or product. The page describes rendering separate
visual, audio, and tactile observations from query parameters; it is synthetic
simulation, not synchronized real-world recording. It could support a narrow
controlled multi-output representation diagnostic only after asset-level
rights, object-family grouping, and task semantics are audited.

### Follow-up: task and data-quality audit

The [publisher's material-classification benchmark](https://github.com/objectfolder/material-classification/tree/e19af7d2a81d7830a01be63a01c99816dc237bec)
defines a concrete seven-class task: infer ceramic, glass, wood, plastic, iron,
polycarbonate, or steel from vision, impact audio, touch, or modality fusion.
Its README reports a random object-level 800/100/100 train/validation/test
split over the 1,000 ObjectFolder objects. It reports FENet at 92.25% vision,
75.89% touch, 95.80% audio, and 96.60% fusion. These are the publisher's
reference results, not results from this repository, and the random object
split is not sufficient for our use without checking product-family and object
category leakage. Selected material labels may correlate with object
categories; a family/category-grouped split and per-class counts are required
before interpreting multimodal gains.

The audit of the official pinned `objects.csv`
(`3c6cd8930b2dcbadb6d94dadf2745c956bdcd236`; SHA-256
`5565b7e8f739194616d5f276e49b6e3bbf34f447f2a07b79ad02b1c23d8b1557`)
found that IDs 101–1000 comprise 855 ABO objects and 45 Google Scanned
Objects. Their material counts are Wood 601, Iron 107, Ceramic 93,
Polycarbonate 45, Glass 24, Steel 21, and Plastic 9. The 45 Polycarbonate
objects are all Google Scanned Objects; the 855 ABO objects contain no
Polycarbonate examples. All nine Plastic objects are ABO. Thus source
collection and material are strongly confounded in this clean 900-object
subset. A model could exploit source/rendering differences, and there is no
cross-source Polycarbonate support with which to test source-invariant
generalization. The first 100 are reused from ObjectFolder 1.0 and have different,
not-yet-reconciled mesh lineage, so they should be excluded from an initial
clean cohort. The 855 ABO source item/marketplace pairs joined to the official
ABO listings metadata with no misses. A first-pass brand/model-number grouping
found 834 groups among 848 objects with model numbers, including nine repeated
groups covering 22 records. This is not a complete product-family mapping;
category, name, dimensions, and visual duplicates still need group review.
Across the full 1,000-object metadata, material counts are Wood 622, Iron 113,
Ceramic 112, Polycarbonate 69, Steel 38, Glass 26, and Plastic 20. The rare
the smallest classes have only 20–38 objects before family clustering.

Rights and usable-data constraints remain separate gates. The ObjectFolder
2.0 page declares CC BY 4.0 and calls out upstream mesh terms; the audited ABO
and Google source pages also declare CC BY 4.0 for their respective assets.
However, the publisher's benchmark code repository at the pinned revision has
no declared code license, and its preprocessed benchmark archive is linked via
Dropbox without a visible dataset license in the README. Neither the code nor
that archive is admitted for reuse. An independent implementation using only
the licensed ObjectFolder 2.0 assets remains a candidate, with attribution and
per-source terms preserved.

The official shard for ObjectFolder objects 101–200 is 3,099,053,334 bytes
compressed. This is a metadata-only HTTP size check. No ObjectFolder 2.0
payload, benchmark archive, media, or weights were downloaded or opened. A
full extraction/render/cache budget and family/category-grouped split are not
yet verified. Therefore ObjectFolder 2.0 is a **conditional data lead for a
narrow material/sensor decision task**, but is still **not admitted for
training for a quality claim**. It can still support a deliberately limited
implementation smoke after rights and storage gates, but its present class
imbalance, source/material confounding, and incomplete family audit make it
unsuitable for a representative fusion-quality result. It cannot establish
video quality, real-sensor robustness, or broad Omni Decision performance.

## Decision and next gate

Do not download, fit, or claim R2 quality from ObjectFolder-Real. The
data shape supports the user's separate-output-loss hypothesis, but current
rights, group count, storage, and task-contract evidence do not justify a fit.
Do not fit or promote a material-fusion model from this candidate as a quality
result. Reconsider only if an adequately sized, source-balanced, family- and
category-grouped cohort can be assembled under verified per-asset terms. Any
future diagnostic must report per-material and per-source results and compare
matched image-only, audio-only, touch-only, and joint conditions. Do not use
the publisher's exposed split or reuse its results for model selection. Do not
treat 1,000 synthetic object IDs as 1,000 independent real-world objects.

This follow-up changes only this report, its source-screen manifest, and the
Roadmap entry. No existing dataset, run, checkpoint, model artifact, legacy
worktree, or PR was changed; no payload was acquired.
