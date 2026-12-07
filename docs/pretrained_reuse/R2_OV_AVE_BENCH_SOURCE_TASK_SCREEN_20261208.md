# OV-AVEBench source/task screen (metadata only)

## Decision

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. This is a strong task-fit lead because its
label definition asks whether a one-second audio segment and its corresponding
video frame describe the same event. Its source rights and independent-group
split are not established by the inspected official materials. Do not download
or fit it until these gates are resolved. No dataset payload, annotation file,
model, evaluation labels, or sealed audit was accessed.

## Pinned source evidence

- Official repository: `jasongief/OV-AVEL`, commit
  `b5fe1d685d0c6d0d6fd80312b5ccde79f9b73ea6` (2025-03-07).
- Pinned repository README blob: `48b0f2b4155bae020d1771b9bd84d8720d1e87be`.
- Repository API reports `license: null`; its root contains a README, figure
  assets, metadata/annotation files and code, but no license file.
- Official CVPR 2025 paper: *Towards Open-Vocabulary Audio-Visual Event
  Localization*, DOI `10.1109/CVPR52734.2025.00783`.
- Paper reports 24,800 videos, 67 event categories, and 13,182/5,798/5,820
  train/validation/test videos. Each video has ten one-second segments. Ten
  crowd annotators performed annotations with a second review round and
  discussion of disagreements.
- Paper says videos were sourced from VGGSound-provided YouTube URLs. It does
  not state a license for OV-AVEBench or grant rights to the underlying videos.
  The original VGG-Sound page describes CC BY 4.0 dataset availability while
  retaining copyright with the original video owners; this does not establish
  rights for OV-AVEBench's extracted and redistributed media.
- Inspected materials split by seen/unseen classes and video counts, but do not
  document uploader, original-video, or other independent-source grouping.
  Therefore their published validation/test split is not accepted as an
  independent group split for this project.

## Task/data assessment

The paper defines a positive one-second segment when audio and the corresponding
visual frame describe the same event, and background otherwise. This provides a
plausible supervised target for testing synchronized audio-video agreement and
temporal event localization. It is not yet the project's supplied-option
Decision contract, and reported annotation review does not prove error rates or
cross-source generalization. A future adaptation would need a new, source-group
split from legally usable data, fixed candidate construction, paired/unimodal
and shuffled controls, and separate confidence metrics.

## Access boundary and primary sources

Only the official paper, repository metadata, README, and file metadata were
inspected. The repository's small metadata/annotation files and the dataset
SharePoint links were not opened. No audio/video, annotations, train/evaluation
labels, or sealed audit were accessed; no downloads, model runs, or GPU use.

- [Pinned official repository](https://github.com/jasongief/OV-AVEL/tree/b5fe1d685d0c6d0d6fd80312b5ccde79f9b73ea6)
- [Pinned official README](https://github.com/jasongief/OV-AVEL/blob/b5fe1d685d0c6d0d6fd80312b5ccde79f9b73ea6/README.md)
- [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_Towards_Open-Vocabulary_Audio-Visual_Event_Localization_CVPR_2025_paper.pdf)
- [Official VGG-Sound source page](https://www.robots.ox.ac.uk/~vgg/data/vggsound/)
