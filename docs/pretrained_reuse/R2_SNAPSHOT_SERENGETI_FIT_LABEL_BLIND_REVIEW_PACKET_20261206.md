# Snapshot Serengeti fit-label blind review packet

## Status

**Packet ready; human review is still pending.** A bounded CPU-only process
prepared a 10-case visual review pack from the frozen 4x fit cohort. It mixes
the five task-level source-label disagreements with five same-task/species
agreement controls. The items use ten distinct fit events and sites. One
control was selected per disagreement, and neither labels nor selection type
is shown in the packet.

The packet is for a reviewer who has not seen the source labels. Two independent
reviewers plus separate adjudication are preferred. No labels were changed and
no image was judged for this report. A reviewer must not open the separate key
before returning a completed form.

## Data and media controls

- Selection source: fit queries only from the 7,931-event scale4x cohort.
- No validation IDs/labels, model predictions, or sealed-audit data were used.
- Five disagreement queries were taken from the pinned task-target audit;
  each was paired with a consensus/Expert-agreeing query of the same task and
  species. All ten events, sites, and media paths are unique within the packet.
- 26 official LILA image objects returned HTTPS 200, matched their declared
  content length, and decoded as JPEG. Total response bytes were 14,616,041.
- Raw JPEGs were kept in memory only. Ten PNG contact sheets are the only saved
  image derivatives. They show source frame order, omit EXIF, and mask the
  bottom 12% where camera/date overlays appear. The mask matches the
  frozen-feature pipeline but can obscure animals; reviewers should mark those
  examples uncertain when needed.
- Packet `README.md`, `review-form.csv`, `packet-manifest.json`, and ten pages
  are under
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-review-packet-attempt-03\`.
- The answer key is stored separately at
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-review-key-attempt-03\answer-key.json`.
  It contains event/site/query IDs, source targets, and whether each case is a
  disagreement or control. It is not in Git or inside the packet folder.

The first generated packet attempt grouped the count options too coarsely and
was not used for review. Attempt 02 fixed the displayed bins; attempt 03 adds
per-source-image fetch/hash/dimension receipts. No response file has been
submitted for any attempt.

## Rights and attribution

The [Snapshot Serengeti project page](https://www.zooniverse.org/projects/zooniverse/snapshot-serengeti/about/research)
states that project images are CC BY 4.0. The [LILA BC record](https://lila.science/datasets/snapshot-serengeti)
describes the metadata release under CDLA-Permissive, requests citation of
Swanson et al. (2015), and says human-tagged images were removed from this
release for privacy. This packet contains only fit events from the already
human-excluded frozen cohort. It remains local; it does not redistribute the
media through Git.

## Reproduction record

- Cohort SHA-256:
  `6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724`.
- Fit task-label audit SHA-256:
  `64adec7f824f6982cf1b40b0400f66409aa70a89a7fdfd8c85c369159cf2d762`.
- Review builder SHA-256:
  `fab6d29ef59f6ab8c91bb290954d0a722235882cca70efe6b8cee77ad0bb115f`.
- Packet manifest SHA-256:
  `eef59fad56fc3256df27951351b1d4017b3fd94c8ec8448b4104f1275e2b10ea`.
- Separate answer-key SHA-256:
  `4a844adde5ffe4e4ad8e8390a7f2d0f15cd02c78d7fb2ad77dc7c646829d1413`.
- All 10 packet aliases match one key row and one blank response row; the
  packet manifest has no event ID, site ID, task target, or case-type field.
  Per-image SHA-256, byte count, dimensions, content length, and MIME type are
  recorded in the external packet manifest.
- [Compact receipt](../../manifests/pretrained_reuse/snapshot-serengeti-fit-label-blind-review-packet-20261206.json).

This is a small, targeted fit-label adjudication aid. It is not representative
label-quality evidence, a model evaluation, or evidence for multimodal fusion.
No training, checkpoint selection, GPU, or paid compute was used.
