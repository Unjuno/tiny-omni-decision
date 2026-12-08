# PULSE source and data-quality screen — 2026-12-08

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. PULSE is a strong research-data design for
temporal sensorimotor learning, but the pinned public dataset card declares
CC BY-NC 4.0 and explicitly prohibits commercial redeployment. It also has no
audio in its released video, and its label space is human activity/action
understanding rather than a general supplied-option Decision contract. No
dataset terms were accepted and no dataset payload, labels, media, or model
weights were accessed.

## Pinned source and screen scope

- Dataset: `velvet-pine-22/PULSE`, Hub revision
  `4317a10eb6bb6b5af2b9512660221b1fe6d451cb` (read-only `git ls-remote` of
  `refs/heads/main`, 2026-12-08).
- Dataset card: [official Hugging Face README at pinned revision](https://huggingface.co/datasets/velvet-pine-22/PULSE/blob/4317a10eb6bb6b5af2b9512660221b1fe6d451cb/README.md).
- Paper: [arXiv:2611.39720](https://arxiv.org/abs/2611.39720).
- Metadata-only review. No gated files, annotations, split files, video,
  signals, checkpoints, or model outputs were loaded; no access terms were
  accepted, no GPU was used, and no fitting/evaluation was run.

## Data quality evidence

The publisher describes 337 recordings from 40 volunteers across eight daily
activity scenarios plus an isolated motion-primitive collection; 282 records
from 36 volunteers have dense annotations with 7,356 action segments. The
five synchronized sensor streams are motion capture, surface EMG, eye tracking,
IMU, and finger-pressure, aligned at 100 Hz. Auxiliary scene-camera video is
available for 280 of 304 task recordings, but it is explicitly outside the
published T1–T7 benchmark protocol and contains no audio.

The annotations combine VLM proposals and human review of every released
segment, with a documented exception workflow for a recording whose hands
were poorly visible. The source supplies five participant-held-out folds for
its task-specific evaluation. This is useful evidence of annotation review
and group-safe validation design, not proof that every label is error-free.

Important support limits are visible in the card itself: only 198/304 task
recordings contain all five sensor streams; pressure appears in 69.7%;
primitive classes are heavily imbalanced (grasp/move/place are 59% of action
segments, while one class has a single segment). The source is thus useful for
studying missing-modality robustness and temporal sensor fusion, but rare-class
accuracy would require careful reporting and likely more independent data.

## Product-fit decision

The dataset's sensor coverage and participant-level folds make it a good
example of the kind of data needed for temporal fusion. Its license and scope
block using it to train or distribute the intended product model: CC BY-NC 4.0
and the card's additional restrictions disallow commercial redeployment.
There is no released audio and no broad text/image/audio/video Decision task.
Therefore it is a research-only reference, not an admitted training or
validation corpus for this product objective. Do not access its gated payload
unless a product-compatible license is independently granted and reviewed.

## Sources

- [Pinned official dataset card](https://huggingface.co/datasets/velvet-pine-22/PULSE/blob/4317a10eb6bb6b5af2b9512660221b1fe6d451cb/README.md)
- [Official PULSE project page](https://scut-hai.github.io/PULSE/)
- [Paper abstract](https://arxiv.org/abs/2611.39720)
