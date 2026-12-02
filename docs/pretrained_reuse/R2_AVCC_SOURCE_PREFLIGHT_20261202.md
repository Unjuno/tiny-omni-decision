# AVCC metadata-only source preflight — 2026-12-02

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_PATH`.

AVCC is a high-relevance *task* lead for audiovisual turn-taking: the authors
describe predicting hold/shift and the next speaker from audio/video, with
speaker-attributed transcripts, face boxes, and a human reference study. The
data card describes 29 conversations from YouTube/Twitch and a whole-video
split of 17 train, 5 validation, and 7 test conversations. This gives
video-level separation but too few validation groups for the project's
provisional 200-group screen.

The pinned dataset card states CC BY-NC 4.0, requires acceptance of access
conditions, and says non-commercial use only. Because this project is
product-directed, this source is not admitted. The underlying online videos
also retain source-specific rights. The GitHub repository's MIT license is
for code; it does not override the dataset terms. No access request was made,
no personal or intended-use information was submitted, and no dataset payload,
transcript, split file, turn event, human answer, audio, or video was opened.

## Metadata captured

- Hugging Face dataset: `Haotian-Qi/AVCC`.
- Dataset revision: `2406cae40c0e158914d63419e2765f665e53e1a7`.
- Author code repository: `Haotian-Qi/MuVAP`, revision
  `1cfe2fdd04eace34557a08980a5d5c22f5089810`.
- Provider card: CC BY-NC 4.0; gated access; non-commercial only.
- Author card counts: 29 videos / 408 segments / 31 hours; split by video:
  17 train videos, 5 validation videos, 7 test videos.
- Author card states 154 human raters supplied 4,290 responses for 1,730
  test events. These are publisher-reported figures only; the annotation
  payload was not opened or independently verified.
- Recordings are from YouTube and Twitch. The dataset card's license does not
  establish rights to those original recordings for this product path.

## Relevance and limits

The task is a meaningful example of a decision model: use recent sound and
visible speaker behavior to predict whether the current speaker continues or
the floor shifts, and optionally which visible person speaks next. It is much
closer to real audiovisual interaction than synthetic AV matching. However,
it is one conversational task family; five validation videos cannot support
broad quality selection, and the card's non-commercial restriction precludes
its use for the current product-directed path. It also does not provide
image-only or sensor decisions.

Do not treat high reported benchmark accuracy as a pass for this project. Do
not access the gated data or its human test answers under this workstream.
Reconsider only if the intended use is explicitly research-only and authorized
by the user, the data terms and source-media rights are acceptable, and a
predeclared low-power task-specific diagnostic is useful despite the group
count. This is metadata screening only; no training, model evaluation, GPU,
or sealed-audit access occurred.

## Primary sources

- [Pinned AVCC dataset card](https://huggingface.co/datasets/Haotian-Qi/AVCC/tree/2406cae40c0e158914d63419e2765f665e53e1a7)
- [AVCC authors' paper](https://arxiv.org/abs/2611.13957)
- [MuVAP source repository](https://github.com/Haotian-Qi/MuVAP/tree/1cfe2fdd04eace34557a08980a5d5c22f5089810)
