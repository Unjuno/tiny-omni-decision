# iNaturalist paired image/audio candidate: class coverage audit (2026-11-30)

## Decision

Do not use this frozen candidate for supervised model fitting or quality
evaluation. After historical identity exclusion it has too little shared
class coverage between train and validation to support an interpretable
species-classification result. No media was downloaded or opened, and no model
was run.

## Frozen source and method

- Candidate manifest: `C:\CodexArtifacts\inat-cc0-paired-image-audio-screen-20261110-attempt-02\candidate-manifest.jsonl`
- Candidate manifest SHA-256: `9e0a4391adcd98947da6f08f6cb7f0b77578a4f3bcc6f8b55c107a05614766c7`
- Source summary SHA-256: `9dc0ae2072454250a007e31fbc79b8b2a2800c13ae7042a4da38ca86e45e245`
- API query: iNaturalist research-grade Aves observations with a CC0 observation,
  CC0 photo and CC0 sound; the frozen screen removed rows matching its hashed
  historical identity inventory.
- Historical inventory recorded 14,967 observations/photos, 9,058 media hashes,
  and 2,746 groups. This is the inventory used by this screen, not proof that
  every prior repository exposure is represented.
- 4,301 historical-overlap rows were removed from the API candidate response.
  The resulting manifest has 109 unique observations: 92 train / 60 observer
  groups and 17 validation / 10 observer groups.

## Label and split coverage

The manifest has 81 taxa in train and 16 in validation, with only 5 taxa present
in both splits. None has at least two observations in each split. Four shared
taxa have one observation in each split; *Turdus philomelos* has four train
observations and one validation observation. No taxon therefore supports a
minimally replicated paired modality comparison on both sides of this split.

The 109 rows contain 99 species-rank labels and 10 subspecies-rank labels. There
are no repeated observation, photo, or sound IDs within the candidate. The
manifest asserts observer-disjoint grouping, but the tiny shared-class support
still makes validation unstable and unsuitable for selecting a model or claiming
image/audio decision quality.

## Interpretation and next data gate

This is a data-coverage failure, not evidence that image/audio fusion or a model
architecture cannot work. Do not merge taxa after looking at model results or
reuse old train/validation media to inflate the cohort. A replacement cohort
must be frozen before media or model access, meet a predeclared minimum number
of independent observer groups per class in both train and validation, retain
explicit per-record licenses for both media, and pass the complete known-ID and
cross-split media-identity gate. Because the historical identity inventory is
not known to cover every prior exposure, candidate rows outside it still need
an explicit exposure/provenance check before admission.

The separate uncommitted downloader review remains relevant: exact byte/media/
normalized-pixel cross-split duplicates must be rejected, perceptual near-
duplicates must be included in the gate decision, and any failed media retrieval
must prevent the cohort from being marked ready. That user-owned worktree was
not edited.
