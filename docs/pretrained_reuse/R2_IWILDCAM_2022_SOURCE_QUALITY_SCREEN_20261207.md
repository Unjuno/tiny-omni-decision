# iWildCam 2022 source and quality screen — 2026-12-07

## Decision

Keep iWildCam 2022 as **`REVIEW_NOT_ADMITTED`**. It is a potentially useful
camera-trap sequence-count source, but neither a usable subset nor a clean
evaluation protocol is established yet. This screen used public source
documentation only; no archive, annotation payload, image, or model was
accessed. No CDLA agreement was accepted, no data were downloaded, and no
training or inference was run.

## Evidence and potential task

The official release documents 201,399 labeled WCS camera-trap images in
36,292 sequences from 323 training locations, plus an unlabeled test partition
with 60,029 images from 91 locations. Each image has a species annotation and
the source metadata provides location, sub-location, sequence, frame number,
and rights-holder fields. Count annotations are available for only 1,780 of
the 36,292 training sequences. The task of predicting animal count across a
burst is materially more temporal than single-frame class recognition.

The official page attributes the count annotations to Centaur Labs but does
not document per-example vote counts, adjudication protocol, inter-rater
agreement, or a count-label quality estimate. Species-label creation quality
is also not established by the pinned competition README. The 1,780 count
sequences must not be treated as expert gold without that evidence.

The dataset also supplies Landsat-8 patches per camera location (39–406
patches per location, median 147), collected during 2013–2019 and covering
6 km² at 30 m resolution. These are not synchronized to the camera-trap
sequence and could leak habitat/location priors. Do not include them in the
initial count task or claim a both-input multimodal result without a separate
necessity protocol. iNaturalist supplements have separate terms and are out
of scope for this screen.

## Data, identity, and rights gates

- The official archive is listed as 169 GB and contains camera-trap images,
  iNaturalist supplements, Landsat patches, and metadata. At screen time D:
  had 49,773,305,856 bytes free and C: had 2,121,093,120 bytes free; the full
  archive cannot fit on either volume. No official bounded subset path was
  verified. Do not start a full download or use cloud storage/compute.
- The WCS camera-trap image data are distributed under CDLA-Permissive 1.0.
  Under the agreement, exercising the granted rights constitutes acceptance;
  it grants use/publication rights subject to conditions but disclaims title
  and non-infringement warranties. No rights were exercised or agreement
  accepted in this screen. Any iNaturalist supplements have separate terms;
  Landsat is stated to be public domain.
- Location is the primary group; sub-location and `seq_id` must remain nested
  within it. The publisher describes train/test location counts, but this
  screen did not inspect the archive's split/ID files or verify that every
  sequence and derivative asset is location-disjoint.
- Exact and near-duplicate overlap with Snapshot Serengeti and other prior
  project caches remains **unknown**. The shared WCS provenance makes a
  media-identity check mandatory before any reuse claim.
- The competition test images have no released labels in the official
  metadata. Do not use them for model selection or attempt to recover labels.

## Reproducible source pins

- Official LILA source page: <https://lila.science/datasets/iwildcam-2022/>.
- Official competition repository:
  <https://github.com/visipedia/iwildcam_comp/tree/34349818ab355496172608b7427a752a40aaad59>.
- Repository README at that revision SHA-256:
  `1b710813fb3470577882519945ce7e671d360906a78c3978815cca42634ee107`.
- Repository Git tree at that revision is
  `18b18ca85feacf0c54e554bb486a7c1d9ab4e9a0` (52 entries, not truncated);
  it contains no train-count CSV or camera-trap annotations. The README points
  to the 169 GB archive for `metadata/train_sequence_counts.csv`.
- Official CDLA-Permissive 1.0 text:
  <https://cdla.dev/permissive-1-0/>.
- The mutable LILA page lists the archive at 169 GB. The archive itself was
  not downloaded, so its current byte length and SHA-256 are **UNKNOWN**.

## Admission conditions

Before considering this source for a narrow Path A sequence-count experiment:

1. Obtain explicit authorization to exercise CDLA-Permissive 1.0 and any
   applicable competition/source terms.
2. Identify an official bounded retrieval path and prove storage headroom while
   preserving the existing C: reserve; no full-archive download is justified.
3. Inspect only permitted TRAIN metadata to count count-labeled sequences by
   location/sub-location/species/count, then freeze a location-group split and
   hash it before any fitting.
4. Establish count annotation provenance and quality, including available
   annotator votes or an independent review plan.
5. Check exact and near-media overlap against Snapshot Serengeti and existing
   caches before using any event as new training or evaluation evidence.
6. Keep the 91-location competition test completely untouched; use only a
   predeclared TRAIN-location development split.

If these gates fail, retain this source as screened but unadmitted. The
current evidence does not justify a model run, satellite fusion, or a quality
claim.
