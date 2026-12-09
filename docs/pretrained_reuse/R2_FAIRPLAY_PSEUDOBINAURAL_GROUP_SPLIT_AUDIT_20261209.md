# FAIR-Play PseudoBinaural Split Metadata Audit (2026-12-09)

## Result

The five PseudoBinaural CVPR 2021 split lists are a substantially better
candidate for a scene-generalization study than FAIR-Play's original random
split 1. This is a split-metadata finding only. FAIR-Play remains
`REVIEW_NOT_ADMITTED` for Decision fitting because no typed Decision labels or
frozen ambiguity rule exist, performer/session independence is not
independently verified, and input necessity for the proposed Decision task has
not been measured.

## Pinned sources and evidence

- FAIR-Play data repository revision:
  `2666d6caf2d126ae43a84841e94e0c9ae24b3e2d`.
- PseudoBinaural repository revision:
  `87f7be08d41748995c561ad1dc7bda453d4ee553`.
- PseudoBinaural split files are under `new_splits/split1..5/{train,val,test}.txt`.
  Their SHA-256 hashes and byte counts are recorded in the accompanying
  manifest.
- The PseudoBinaural paper says the original 10 random splits can place clips
  from the same reconstructed long camera recording and scene in train and
  test. Its authors cluster clips by scene, reconstruct clip order, and select
  validation/test videos whose scenes are absent from the other videos; they
  report five non-overlapping splits. The official FAIR-Play README likewise
  points to these as five more challenging splits with no or less scene
  overlap.

This is source-author evidence about how the split was constructed. The public
text lists contain clip IDs, not a separate scene-group assignment, so this
audit cannot independently recompute scene-level disjointness. It does
independently verify the partition and coverage properties below.

## Local checks

The 15 pinned text files were obtained from repository metadata only. No media,
annotations, pretrained weights, GPU, or sealed audit were accessed. Each
file's hash was computed locally. For every split 1 through 5:

- train/validation/test contain 1,497 / 187 / 187 unique clip IDs;
- all 1,871 IDs are covered exactly once within that split;
- there are zero clip-ID intersections between train, validation, and test;
- every listed ID matches an ID in the official FAIR-Play split-1 HDF5
  indices; there are no missing or extra IDs.

The paper's scene separation is not the same as participant separation. The
split lists do not expose performer/session IDs, and this audit does not
establish those groups are disjoint. Since several clips may derive from the
same performance or musician, that independence remains **UNKNOWN**.

## Data-quality decision

For any future bounded audio-visual experiment, prefer the five PseudoBinaural
partitions over the original random split, and freeze one split for
development before looking at outcomes. Do not treat their five partitions
as five independent random seeds: they are constructed folds from the same
1,871 recordings and share most training data across runs. Use a separate
source-held-out audit only if performer/session identity can be recovered and
the task labels are independently validated.

Before fitting, the proposed spatial-choice target still needs a deterministic
mapping from audio/video and source binaural channels, a minimum evidence
threshold, an ambiguity/abstention policy, and audio-only/video-only/joint plus
modality-corruption controls. Otherwise a model can exploit room, instrument,
or recording cues without solving the intended cross-modal decision.

## References

- [PseudoBinaural repository](https://github.com/SheldonTsui/PseudoBinaural_CVPR2021)
- [Xu et al., CVPR 2021 paper, Section 4.1](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_Visually_Informed_Binaural_Audio_Generation_without_Binaural_Audios_CVPR_2021_paper.pdf)
- [Official FAIR-Play repository](https://github.com/facebookresearch/FAIR-Play)
