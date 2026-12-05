# E-MM1 source screen — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. E-MM1 is a promising multimodal
matching-data source, but its database license does not grant rights to the
underlying media, its source inventory spans many datasets with unresolved
item-level terms, and the published material does not establish independent
group-disjoint train/validation support for the human-rated examples. It also
does not provide a direct audio-video rating pair. No LFS files, assets,
annotations, or benchmark examples were downloaded or opened; no model or GPU
run was started.

## Pinned publisher evidence

- Official project: [E-MM1](https://github.com/encord-team/E-MM1)
- Audited publisher `main` revision: `803f1ddd036a6deab5ccd00ce43b6c47894d4b20`
  (resolved with `git ls-remote` on 2026-12-05).
- The pinned repository's [`LICENSE.md`](https://github.com/encord-team/E-MM1/blob/803f1ddd036a6deab5ccd00ce43b6c47894d4b20/LICENSE.md)
  applies ODC-By to the database structure and rights, while its preamble and
  section 2.4 explicitly exclude rights in the individual contents. The
  publisher's [`SOURCE_DATASETS.md`](https://github.com/encord-team/E-MM1/blob/803f1ddd036a6deab5ccd00ce43b6c47894d4b20/SOURCE_DATASETS.md)
  attributes the source media to AudioCaps, AudioSet, VGGSound, WavCaps, COCO,
  Flickr30k, Conceptual Captions, ImageNet, InternVid, VidGen-1M, VALOR,
  VideoRefer, and OpenShape.
- The pinned [`README.md`](https://github.com/encord-team/E-MM1/blob/803f1ddd036a6deab5ccd00ce43b6c47894d4b20/README.md)
  describes an automated 100M-group pool, a 1M human-rated subset, and EShot,
  an audio–point-cloud benchmark with five-rater consensus. Its human-rated
  subset covers audio–points, image–points, video–points, and audio–image
  pairings; the README says there is no audio–video pair in this subset.
- The publisher's [`DOWNLOAD.md`](https://github.com/encord-team/E-MM1/blob/803f1ddd036a6deab5ccd00ce43b6c47894d4b20/DOWNLOAD.md)
  warns that a full clone is about 13 GB and says each metadata row records a
  source dataset and declared dataset license. This does not establish that
  every asset's rights permit product-directed model training.

## Data value and limitations

This is a better data-quality lead than a large collection of automatically
generated labels alone: the 1M subset contains human good/partial/bad
pair-match judgments, including hard negatives, and the publisher describes
clustering and graph-based sampling intended to improve diversity and reduce
sample overlap. Those steps do not by themselves establish a group-disjoint
split, label agreement, or a fresh independent evaluation cohort. No group
counts, annotator-level agreement table, or split hashes were verified in this
metadata-only screen.

The separate EShot task is more strongly labeled by consensus, but it evaluates
audio against point clouds, not the desired text/image/audio/video combination.
The human-rated subset can potentially support useful typed-option Decisions,
but its pairwise ratings should not be presented as broad multimodal reasoning
or as proof that both inputs are necessary. Any later task must compare each
modality alone, text/prompt alone, and the paired inputs on the same
source-disjoint examples.

## Admission blockers and next action

1. Resolve item-level and source-dataset training rights for a precisely
   filtered subset, including restrictions on source media and any inherited
   terms. The ODC-By database license alone is insufficient.
2. Before downloading media, inspect only the pinned metadata needed to count
   per-source license strata, modalities, identities, duplicates, and pair
   label support. Keep all evaluation examples sealed.
3. Establish source asset and caption/parent identities and freeze grouped
   splits; report independent groups and annotator agreement per target.
4. Admit a small subset only if rights, task utility, group support, overlap,
   label quality, and local storage all pass. Prefer the human-rated subset
   over auto-retrieved pairs for supervised Decision evaluation.

For now, preserve E-MM1 as a **metadata-screened candidate**, not a training
dataset or quality result. This is a source/data gate, not evidence for or
against any model architecture.
