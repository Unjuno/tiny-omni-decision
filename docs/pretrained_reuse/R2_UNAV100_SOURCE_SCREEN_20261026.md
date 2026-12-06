# UnAV-100 audio-visual source screen — 2026-10-26

## Scope

Read-only license/task/split preflight for UnAV-100 as a possible natural
audio-video Path A task. Only the official split CSV was downloaded; no event
annotations, extracted features, source videos, or media references were
opened. No model was run or trained.

Pinned sources inspected:

- Project site: [UnAV-100](https://unav100.github.io/).
- Official code: [`ttgeng233/UnAV@1609deba4fbaf25222c6ee6c7d43b0d0ddfab20d`](https://github.com/ttgeng233/UnAV/tree/1609deba4fbaf25222c6ee6c7d43b0d0ddfab20d).
- Hugging Face dataset card: [`ttgeng233/UnAV-100@daeb88bc14eeff48f8a4ac2836b67f6c350f847b`](https://huggingface.co/datasets/ttgeng233/UnAV-100/tree/daeb88bc14eeff48f8a4ac2836b67f6c350f847b).
- Published dataset paper: [CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Geng_Dense-Localizing_Audio-Visual_Events_in_Untrimmed_Videos_A_Large-Scale_Benchmark_and_CVPR_2023_paper.html).

## Dataset and split metadata

The project describes dense localization of audio-visual events across 100
categories in more than 10,000 untrimmed videos. It publishes a CSV whose rows
contain YouTube ID, start time, end time and train/validation/test assignment.
The official CSV was saved outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2/unav100-source-screen-20261026/download_video.csv`.

| Split | Rows | Unique video IDs | Duplicate IDs across splits | Invalid/nonpositive spans |
|---|---:|---:|---:|---:|
| Train | 6,489 | 6,489 | 0 | 0 |
| Validation | 2,134 | 2,134 | 0 | 0 |
| Test | 2,167 | 2,167 | 0 | 0 |
| **Total** | **10,790** | **10,790** | **0** | **0** |

The split preflight establishes unique YouTube IDs in the published CSV, not
semantic scene independence, independence from this project's previous media,
or correctness of the event annotations. Those remain unverified. CSV receipt:
294,050 bytes, SHA-256
`f1f9b36e607ed0cea04e818cf23027acd1cec4cdd9b7c118c93408e5654be735`.

The pinned Hugging Face file-tree metadata also lists 13 raw-video archive
chunks totaling 65,775,604,313 bytes (61.26 GiB) and three annotation Parquet
files totaling 555,820 bytes. These are metadata sizes only; none of those files
was fetched. The archive size is a material local-storage cost in addition to
the unresolved terms and media-rights questions.

At this screen, the local C: drive had 10.79 GiB free, so the complete listed
video archive would not fit. No disk cleanup, partial archive download, cloud
storage, or alternate compute was used.

## Task fit and representation path

The authors describe event labels with temporal boundaries, making this a much
closer natural AV candidate than transcript-only corpora. The official code
repository says the release contains annotations and extracted audio/visual
features; its README identifies VGGish audio and I3D RGB/flow visual features.
Those are not the project's pinned EfficientAT/VideoPrism representations, so
they cannot stand in for a Path A comparison without a separately justified
encoder audit. Raw-video extraction would require retrieving the source videos
from YouTube. Before any fit, define a caller-option probability target from
the event labels, retain concurrent-event semantics, and include audio-only,
video-only, aligned AV, and source-shuffled controls.

A read-only inspection of the pinned baseline config and dataset loader shows
2048-dimensional visual features, 128-dimensional audio features, a 100-class
temporal event detector, and max sequence length 224. Its published evaluator
reports detection mAP over temporal-IoU thresholds 0.1–0.5, not calibrated
supplied-option probabilities. Therefore using its annotations would require
an explicit task/target adapter and a separate probability-quality evaluation;
reproducing the original detector alone would not satisfy this project's
Decision contract.

## Rights and access discrepancy

### Author-linked Google Drive metadata recheck (2026-10-26)

The official repository collaborator [`ttengwang` linked a Google Drive
folder](https://github.com/ttgeng233/UnAV/issues/6)
in response to a dataset-access request. A read-only HTTP fetch of that
folder's listing and its `features` subfolder returned HTTP 200. The visible
metadata lists `download_video.csv`, `unav100_annotations.json`,
`model_unav100.pth.tar`, and the feature archives
`audio_features_vggish.tar.gz`, `visual_features_i3d_rgb.tar.gz`, and
`visual_features_i3d_flow.tar.gz`. No file payload was fetched or opened in
this recheck. The folder listing does not provide a separate license for each
artifact, so an author-linked download location does not resolve the license
or source-video-rights discrepancy below. C: had 11,567,124,480 bytes free at
the time of this metadata check; no download was attempted.

- The project site states that the UnAV-100 dataset is available for
  commercial/research use under CC BY 4.0, while explicitly saying copyright
  in the videos remains with the original owners.
- The Hugging Face dataset card at the pinned revision declares
  `CC-BY-NC-SA-4.0`.
- The official code repository is MIT-licensed; that code license does not
  resolve the conflicting dataset-card terms or grant rights in YouTube source
  recordings.

Because the primary publication surfaces give conflicting dataset terms and
the original video rights are retained, do not choose a permissive
interpretation. Treat the candidate as **REVIEW / not admitted** until the
maintainers clarify which data components carry which terms and the source
videos' reuse rights are established. No Baidu payload, annotations, features,
or videos were fetched in this screen.

## Decision

UnAV-100 is the strongest newly screened natural AV task lead so far: its
published split CSV is large and video-ID-disjoint, and its labels describe
temporally localized events. It is not yet an admissible training or quality
source because the dataset-license declarations conflict and video rights are
not resolved. Keep the R2 natural-AV gate open; do not fit, evaluate, or inspect
the test labels/media until terms, source identity overlap, and the Decision
target are resolved. No quality claim follows from this metadata-only screen.

## 2026-12-07 official-paper data-quality follow-up

This additive review used only the official project page and CVPR paper. The
paper says the authors manually checked candidate videos for the presence of
audio-visual events, then crowd-annotated category and start/end times. The
annotation team checked the results and a separate crowdworker group checked
them again. It reports 30,059 events in 10,790 videos, with multiple events in
many videos, and says a multilabel strategy was used to balance the 3:1:1
video split. This is materially better documented label construction than the
single-author-per-item TRECVID candidate. The split CSV integrity and zero
YouTube-ID overlap were already measured above.

The paper does not report inter-annotator agreement statistics, and its
authors' expectation that event boundaries are clear is not a measured
reliability estimate. The data are dense AV event localization labels rather
than supplied-option probabilities. A future Decision adaptation could ask a
binary event-presence question at a fixed time/window, but must preserve
co-occurring events and validate audio-only, video-only, aligned, shuffled and
stale-input controls on video-disjoint groups. That adaptation is only a
candidate protocol; no labels were converted and no model was evaluated.

The official project page explicitly states CC BY 4.0 for the dataset and
separately says original video copyright remains with video owners. This
clarifies the official dataset-level statement but does not grant rights to
retrieve or process each YouTube recording. The third-party Hugging Face
mirror's conflicting CC BY-NC-SA declaration is not used. For product-directed
work, keep the source **not admitted** until the exact official annotation or
feature artifact scope and an admissible media/feature path are verified; no
archive, feature, annotation or video payload was accessed in this follow-up.

Official source snapshots fetched in memory on 2026-12-07 (no local copies):

| Source | Bytes | SHA-256 |
|---|---:|---|
| [Official project page](https://unav100.github.io/) | 22,105 | `5BD98B889766C7CD5A4FF4E4DC2867E103C0CEA8E797971AEB3DCECF39CA1890` |
| [CVPR 2023 paper PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Geng_Dense-Localizing_Audio-Visual_Events_in_Untrimmed_Videos_A_Large-Scale_Benchmark_and_CVPR_2023_paper.pdf) | 4,909,068 | `161AA79CF70023DA1DDAA43D0E3202FA78C66F94B5FA97B9D667E90172D362BE` |

The disposition remains `REVIEW / NOT ADMITTED`; this follow-up strengthens
the data-quality case but does not resolve underlying-media rights or prove
that a compact pretrained-reuse readout can achieve product-quality Decisions.

### 2026-12-07 upstream video-rights lineage check

The CVPR paper says UnAV-100 selected VGGSound categories, downloaded the
corresponding original YouTube videos, and manually screened the resulting
clips. The official VGGSound page and its pinned repository license both state
CC BY 4.0 dataset terms and separately reserve copyright in videos to their
original owners. This corroborates that the UnAV project-level CC BY notice
does not by itself establish reuse permission for the underlying recordings.
The repo license is MIT for code and is not applied to data. No VGGSound media,
UnAV feature, annotation archive, or share-page content was accessed.

Pinned upstream source files fetched in memory on 2026-12-07:

| Source | Revision | Bytes | SHA-256 |
|---|---|---:|---|
| [VGGSound official README](https://github.com/hche11/VGGSound/blob/9bbc7491c054a203e53584c0065df336e1322bb7/README.md) | `9bbc7491c054a203e53584c0065df336e1322bb7` | 4,027 | `6EF91621DF8A492C09CD9B3E75DF34CDC4C04CF62C5A6F2DB2A469D1E977B62D` |
| [VGGSound dataset terms](https://github.com/hche11/VGGSound/blob/9bbc7491c054a203e53584c0065df336e1322bb7/LICENCE.txt) | `9bbc7491c054a203e53584c0065df336e1322bb7` | 1,324 | `FD7E642425D19DF8687B6B30EB3198EA77B69D893F32FEC3782601A35A88266E` |

The README and license were retrieved directly from the public Git repository;
no Git clone, data archive, or video fetch occurred. The exact upstream YouTube
asset reuse rights remain `UNKNOWN` and the candidate remains `REVIEW`.

### Candidate-manifest correction

The prior candidate manifest overclaimed `media_redistribution_allowed: true`
for the combined annotation/feature component and called the official split
unverified despite the measured zero YouTube-ID overlap. The manifest now
records video-ID-disjoint splits while retaining unknown scene/pretraining
independence, and sets composite/commercial/training/redistribution decisions
to unresolved where artifact scope is not pinned. The raw-video component
remains `PER-SOURCE` with every permission unknown; project trust remains
`review`. `validate-dataset-manifest` passes and reports the entire candidate
and both source components as `REVIEW`. No allowlist or data catalog changed.
