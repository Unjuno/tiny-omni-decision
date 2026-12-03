# GALAXY video-speech-text source screen (2026-12-04)

## Decision

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT_OR_QUALITY_SELECTION`.

GALAXY is a potentially valuable scale and domain-diversity source, but the
public record does not provide enough evidence to admit it here. The paper's
task is audiovisual speech recognition (ASR), not calibrated option-based
Decision. The author-associated Hugging Face dataset page has no dataset card
or license declaration. Its underlying videos are downloaded from YouTube, and
the paper's footnote specifically says the education domain is sourced from
YODAS Creative Commons material; this does not establish rights for the other
domains or for the full corpus. The paper also describes a separately curated,
visual-text-correlated test set. No media, transcripts, sample rows, or test
payload were accessed.

## Pinned public evidence

- The official Interspeech 2025 paper reports 48,214 videos, 8,270 hours,
  11,807,029 utterances, and 16 domains. It describes filtering based on
  speech-text alignment and a high visual-text-correlation test subset of 782
  utterances. The paper is linked from the official ISCA archive:
  <https://www.isca-archive.org/interspeech_2025/wu25e_interspeech.pdf>.
- The paper links an author GitHub repository at
  <https://github.com/wyh2000/GALAXY>; the repository lookup returned HTTP 404
  during this screen, so it supplied no access or licensing evidence.
- An author-associated Hub repository exists at
  <https://huggingface.co/datasets/Yihan2023/GALAXY>. Its page reports 1.43 GB
  of files and an update date of 2025-09-03, but says there is no dataset card.
  The public metadata inspected here does not establish a license, exact split
  definitions, group identities, or whether the files are training-only.
- A separate author-associated repository named
  <https://huggingface.co/datasets/Yihan2023/galaxy_sampled_testset_500> is
  named as a sampled test set. It was not opened beyond public metadata and is
  treated as evaluation material, not a source for training or selection.

The paper describes collecting the videos from YouTube and using the YODAS
English subset for speech and corresponding text. It reports an ASR-plus-filter
quality process, not independent human verification of every transcript. The
paper's statement that the education domain is the largest because YODAS data
only includes Creative Commons content leaves the rights of the remaining
domains unestablished. This is an inference from the stated scope, not a claim
that the other domains are necessarily unlicensed.

## Data-quality and task fit

The large utterance count is nested in 48,214 source videos; it is not an
independent-example count. The paper reports video-level data collection, but
the reviewed public materials do not expose source-channel/person identities,
split-level video counts, or an audit proving group-disjoint train/validation
splits. The 782-item test set is curated for visual-text correlation and is
already used in the paper's evaluation; the separate 500-sample repository is
also explicitly test-named. Neither is eligible for this project's iterative
model selection.

The source may be relevant to ASR-style auxiliary learning if its full rights,
training-only files, and source-group splits are established. It does not by
itself provide verified labels for text/image/audio/video Decision tasks or
prove that each modality is necessary for an option choice. Therefore, its
scale does not pass the current data-quality gate and cannot justify fitting a
new branch or fusion architecture.

## Actions and limits

- Read the official paper and public author-associated Hub metadata only.
- Did not download any corpus file, play media, inspect transcripts or sample
  rows, open the test payload, accept a license, or contact the authors.
- Did not run a model, use a GPU, or modify any existing dataset, run, or
  checkpoint.

Machine-readable evidence and disposition:
[`galaxy-source-screen-20261204.json`](../../manifests/pretrained_reuse/galaxy-source-screen-20261204.json).

Reconsider only if the authors publish explicit training-use terms covering
the exact media files, a manifest separating train from all evaluation data,
source/video identity groups, and a Decision-relevant task or a justified
auxiliary-training protocol. Do not access the separately named test set.
