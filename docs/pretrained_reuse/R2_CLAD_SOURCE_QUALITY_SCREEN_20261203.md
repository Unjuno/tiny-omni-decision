# CLAD source-quality screen — 2026-12-03

## Scope

Metadata-only screen of the official University of Leeds data record and the
associated CLAD paper. No video, RGB-D frame, skeleton, annotation archive, or
sample archive was downloaded or opened. No model, feature cache, GPU, public
evaluation, or sealed-audit data was used.

## Source and reuse terms

The institutional repository describes the Complex and Long Activities Dataset
(CLAD), DOI [10.5518/249](https://doi.org/10.5518/249), and declares CC BY 4.0
for its listed annotation, compressed-video, and skeleton files. The dataset
page describes RGB-D/video, point clouds, automatically generated skeletons,
and crowdsourced annotations. The paper says point clouds are available upon
request and the online dataset is 222 GB; the listing separately shows 83 MB
compressed videos, 166 MB skeleton tracks, 219 kB annotations, and a 10 GB
sample. These published sizes refer to different contents/representations and
must be reconciled before any acquisition.

Sources: [University of Leeds dataset record](https://archive.researchdata.leeds.ac.uk/254/);
[Tayyub et al., CLAD paper](https://arxiv.org/abs/1709.03456).

## Data and label quality

The paper reports 62 recordings, five actors, one or two actors per scene, and
three top-level contexts (breakfast, restaurant lunch, and office work). Each
recording contains multiple activities. Actor IDs are available in the source
format, so person grouping is possible, but five people cannot support the
project's provisional 200-independent-group screen or a strong person-held-out
quality claim. Grouping by the 62 recording files would not create 62
independent people; the same actors recur across recordings and the scenes were
recorded in one lab.

The crowd annotation interface accepted unconstrained free-form activity
labels, rather than a fixed option ontology. The examined source metadata does
not establish a fixed benchmark split or a calibrated Decision task with
supplied choices. Mapping the descriptions to classes would introduce a new
normalization/labeling decision that requires a separately specified protocol
and validation. Per-class independent-person support and annotator agreement
were not verified in this metadata-only screen.

## Disposition

`NOT_ADMITTED_FOR_PATH_A_FIT`. The license is promising, and RGB-D plus
skeleton data could support a narrow video/sensor study, but the five-actor
pool, three contexts, open-text labels, and unresolved grouped class support
are insufficient for the current quality goal. Do not acquire the 10 GB sample
or full dataset for this objective. Reconsider only if the authors provide a
larger independent cohort or a prospectively justified narrow task with
adequate actor-disjoint class support and verified label agreement.

This is a source screen, not a model result. No accuracy claim is made.
