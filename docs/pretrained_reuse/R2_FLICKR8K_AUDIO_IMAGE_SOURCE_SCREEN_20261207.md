# Flickr8k spoken audio/image source screen — 2026-12-07

## Decision

`PROMISING_TASK_SHAPE; NOT_ADMITTED_PENDING_LAYER_RIGHTS_AND_SPLIT_AUDIT`.
The official MIT corpus page describes 40,000 spoken captions paired with
8,000 natural images, a useful audio-image grounding task. The audio archive
does not contain the associated images or original text captions. The official
Flickr8k source says it cannot republish the Flickr images for copyright
reasons and supplies links instead. Individual image rights therefore remain
unverified. The audio corpus is offered under CC BY-SA; its compatibility with
the intended model artifact and distribution policy has not been resolved.
Do not download or fit this source yet.

## Pinned official evidence

- Audio corpus page: [MIT SLS Flickr Audio Caption Corpus](https://sls.csail.mit.edu/downloads/flickraudio/index.cgi).
- The page reports 40,000 spoken captions for 8,000 natural images, collected in 2015, and says the audio release excludes the original text captions and images.
- The audio archive is listed as 4.2 GB with publisher MD5 `9d078f1f150c26e864aa64d1d733779a`. This is only a publisher checksum; a future acquisition would also need an independently computed SHA-256.
- The audio page states CC BY-SA and links to the [CC BY-SA 4.0 deed/legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode).
- The linked original [Flickr8k source page](https://hockenmaier.cs.illinois.edu/data.html) states it cannot republish the Flickr images for copyright reasons and provides image links. This screen did not access the sign-up/download form or individual Flickr pages.
- The original MIT paper describes 40,000 spoken captions collected using Amazon Mechanical Turk and an image/speech correspondence task. It does not establish a speaker-disjoint split or per-image redistribution rights.

## Possible task and limits

The task shape could support a supplied-option Decision: given a spoken caption,
rank candidate images, while an aligned text-caption target could provide a
separate language loss if the original captions are legally usable and exactly
matched. The published audio release alone cannot supervise the text loss.
Use image IDs as groups; keep all captions for an image together. Speaker
identity and speaker-disjoint split support must be verified from publisher
metadata before modeling. The 40,000 caption count is not 40,000 independent
image groups; the source page reports 8,000 images. This source has no video or
sensor input and cannot establish four-modality quality.

## Admission gates

1. Resolve the audio CC BY-SA obligations for training and any resulting model
   artifact; do not infer that the repository's license overrides them.
2. Establish rights for the original Flickr images and text captions at the
   exact item level, or obtain a rights-cleared alternative image source with
   the same alignments.
3. Verify audio/image/text ID joins, transcript quality, the actual speaker
   count, and a split disjoint by both image identity and speaker.
4. Check the option-generation protocol for caption overlap and language-only
   shortcuts before freezing a decision benchmark.
5. Confirm a storage plan. The audio archive alone exceeds the current C: free
   space; no archive or media was acquired in this screen.

This is a metadata-only candidate screen. No audio, image, transcript,
annotation values, model, checkpoint, GPU, or sealed audit was accessed. No
existing run, worktree, or dataset was modified.
