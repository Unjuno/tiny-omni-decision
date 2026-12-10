# EgoInertia-MI rights recheck — 2026-12-10

## Decision

Keep `REVIEW_NOT_ADMITTED` for the product-directed Path A corpus. The latest
author-controlled Hugging Face dataset metadata identifies the pinned dataset
revision as manually gated and tagged `CC-BY-NC-SA-4.0`. Its dataset card says
access is restricted to approved academic, educational, and non-commercial
research. This is incompatible with treating it as an admitted product-fit
source without a separate, explicit permission grant.

## What remains attractive

The author project page describes 19 activities, synchronized egocentric video
and IMU, recordings keyed by participant/session/recording, and subject-disjoint
folds with 12 train, 2 validation, and 3 test participants. That is a better
task shape for a narrow temporal video-plus-sensor experiment than many
unpaired candidate sources. The target conditions are simulated impairment
levels in healthy volunteers; this is not clinical diagnosis or a proxy for
real-world impairment performance.

## Pinned metadata checked

- Dataset repository: `fatemah-alh/EgoInertia-MI`
- Hub commit: `3f8c970bf85aca8ba8162ff931da48163c8f047f`
- Hub API reports `gated=manual`, `private=false`, license
  `cc-by-nc-sa-4.0`, and only `.gitattributes` / `README.md` in the public file
  listing. No data files were downloaded or opened.
- The Zenodo DOI endpoint is `10.5281/zenodo.21128233`. Its public API returned
  no files for the restricted record at this check; this is not evidence that
  the underlying dataset is absent.
- The official project page still asks users to request dataset access and
  says use must follow the dataset license. Its described folds have
  12/2/3 subjects, or 17 subject slots per fold.

The prior 2026-10-29 screen had not identified a dataset license. This pinned
Hub recheck narrows that uncertainty: the public card's non-commercial terms
are a disqualifying gate for this product-directed fit unless a separate
permission grant is obtained. The source is retained as a research design
reference only.

## Boundaries and next use

No access request was submitted, no personal or institutional information was
provided, and no gated file, annotation, video, IMU, checkpoint, or sealed
audit was accessed. Do not request access or treat code/paper terms as covering
the dataset. If the project later runs a strictly non-commercial study, first
resolve the access conditions, participant/privacy scope, attribution and
retention terms, exact release inventory, and grouped label support. Any study
must compare video-only, IMU-only, and joint input with modality perturbation
controls and report the simulated-condition limitation.

## Sources

- [Author's project page](https://fatemah-alh.github.io/EgoInertia-MI-Page/)
- [Pinned Hugging Face dataset revision](https://huggingface.co/datasets/fatemah-alh/EgoInertia-MI/tree/3f8c970bf85aca8ba8162ff931da48163c8f047f)
- [Pinned Hub API metadata](https://huggingface.co/api/datasets/fatemah-alh/EgoInertia-MI?revision=3f8c970bf85aca8ba8162ff931da48163c8f047f)
- [Zenodo record](https://doi.org/10.5281/zenodo.21128233)
