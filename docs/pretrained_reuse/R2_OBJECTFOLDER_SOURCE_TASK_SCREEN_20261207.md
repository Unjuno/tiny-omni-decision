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

## Decision and next gate

Do not download, fit, or claim R2 quality from ObjectFolder-Real. The
data shape supports the user's separate-output-loss hypothesis, but current
rights, group count, storage, and task-contract evidence do not justify a fit.
If ObjectFolder 2.0 is considered next, perform a metadata-only audit of
`objects.csv`, duplicate/family groups, source mesh lineage and per-asset
licenses; then define a task with a meaningful fixed target and held-out
object families. Do not treat 1,000 synthetic object IDs as 1,000 independent
real-world objects.

No existing worktree, PR, dataset, run, checkpoint, or artifact was changed.
