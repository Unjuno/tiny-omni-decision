# R2 ASPED v.b source and data-quality screen — 2026-12-04

## Disposition

**Do not acquire or fit ASPED v.b for the current product-directed multimodal Decision path.** Its high media volume does not represent a large number of independent settings: the pinned repository contains four collection dates at one physical location. The publisher reports 20 camera/setup recording sessions, but these are nested within the same four collection periods and one street; they are not 20 independent sites or 200 independent recording groups. The project reports per-second pedestrian counts automatically generated from video using Mask2Former trained on MS-COCO (prediction threshold 0.7), without an independent human label audit. The task is audio-based pedestrian detection; the data card does not establish that a product Decision target requires both audio and video.

The pinned Hugging Face tree lists 690 data files (260 audio, 215 label, 215 video) totaling 1,161,160,200,662 bytes (about 1.16 TB decimal). This exceeds current D: free space by a wide margin. No media or annotation payload was downloaded or opened.

## Pinned evidence

- Dataset repository: `urbanaudiosensing/ASPEDvb`, revision `a7fc7e3bed053b3641cca521610ae2ba2483de19`.
- README SHA-256: `2f3e32a6d84652fb163c6e12c01803aa3e6d09c113e932ff61fbf5f87f532a8f`.
- Canonical sorted file-index SHA-256 (`path<TAB>size<TAB>git-object-id`, newline-delimited): `d549be5f17e506ebb727f373e43991cd58697b5091892fefd00f6d699192445a`.
- The Hugging Face dataset card and project page state CC BY 4.0. This screen does not independently resolve component-level rights.
- The DCASE 2025 paper describes an 80/10/10 random data split, not a demonstrated location/session-disjoint split. It also reports cross-dataset balanced accuracy of 66.48% for v.a→v.b and 64.77% for v.b→v.a, showing that even the published narrow audio task has substantial domain shift. These are the paper's task-specific metrics, not results for this project.

## Data-quality interpretation

The labels are pseudo-labels derived from a vision model, not independent human ground truth. Because pedestrian counts are obtained from video, a video-only path may recover label-generation artifacts; an audio/video fusion gain would need query-only, audio-only, video-only and fused controls, with group separation by collection date and explicit obstruction handling. The release has only four independent collection sessions, a single street, no verified product Decision option task and no source-level evidence that both inputs are required. It therefore fails the ROADMAP R2 independent-group and task-necessity screen even before storage cost.

ASPED v.a is a separate release and was not treated as interchangeable with v.b. The older paper describes multiple campus locations, but its labels are likewise generated through video analysis. It needs a separate pinned rights, group and label-quality audit before consideration.

## Scope

Metadata-only review at the pinned revision. No audio/video/annotation payload, model, feature cache, public test labels, sealed audit, or GPU was accessed. No corpus was admitted and no training or evaluation was run. Machine-readable receipt: [`aspedvb-source-data-quality-screen-20261204.json`](../../manifests/pretrained_reuse/aspedvb-source-data-quality-screen-20261204.json).

## Sources

- [Pinned dataset card](https://huggingface.co/datasets/urbanaudiosensing/ASPEDvb/tree/a7fc7e3bed053b3641cca521610ae2ba2483de19)
- [Project page: ASPED v.b sessions, recording sizes and label-generation method](https://urbanaudiosensing.github.io/ASPEDb.html)
- [DCASE 2025 paper](https://dcase.community/documents/workshop2025/proceedings/DCASE2025Workshop_Kim_20.pdf)
- [ASPED v.b paper record](https://arxiv.org/abs/2509.19295)
