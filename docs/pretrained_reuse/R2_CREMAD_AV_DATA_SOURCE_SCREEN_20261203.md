# CREMA-D audiovisual source screen — 2026-12-03

## Decision

CREMA-D is a promising **narrow audio/video perceptual-decision research
lead**, but it is **NOT ADMITTED FOR PRODUCT-DIRECTED FITTING**. It supplies
human ratings for voice-only, face-only, and audiovisual views of acted emotion
clips, which makes matched modality controls possible. It has only 91 actor
groups, below the roadmap's provisional 200 independent-group screen, and the
release terms and identifiable face/voice use need product-specific review.
No data payload was downloaded, no access form was submitted, and no model,
GPU, or held-out labels were used.

## Pinned source and rights evidence

- Official repository: `CheyneyComputerScience/CREMA-D`, branch `master` at
  commit `1658cd342dff90010aa843eaeebd53610a08b1dc` (2025-03-21).
- Pinned `README.md` Git blob: `394e5758ef79b060a53fc5d083a017b552598d84`.
- Pinned `LICENSE.txt` Git blob: `941b7e9eb2ccbc86efb34d5d2f94a1e744d2e56a`;
  retrieved text SHA-256:
  `e76747a4efa4b338914bb3f930b5d3d3c3ac15b886bbabf897f6a19731f987f8`.
- The publisher states that the database is under ODbL 1.0 and individual
  contents under DbCL 1.0. DbCL explicitly grants commercial copyright use but
  requires compliance with ODbL. ODbL explicitly permits commercial database
  use; it requires attribution notice when a produced work is publicly used,
  and share-alike for public use of derivative databases. These are the stated
  terms, not a legal determination that a particular model artifact qualifies
  as a produced work or satisfies every obligation. Legal review is still
  required before product-directed use or release.
- The source homepage requests users who access the repository to complete a
  community tracking form. No form was submitted and no personal details were
  provided. The homepage reports about 7.55 GB for a full Git-LFS clone; no
  media or LFS objects were fetched.

## Task and data quality

The publisher describes 7,442 original clips from 91 actors, with 12 fixed
sentences, six acted emotions, and four expression intensities. A total of
2,443 crowd raters assessed clips in voice-only, face-only, and audiovisual
conditions; the project reports that 95% of clips have more than seven
ratings. The release includes per-condition vote counts and agreement values,
so ambiguity can be measured rather than discarded by an unreported threshold.

An eventual narrow task could ask which of six emotion labels best matches the
crowd-perceived expression. It must use the corresponding voice-only,
face-only, or audiovisual crowd votes as targets; actor-intended labels are not
the same construct as perceived labels. A matched audio/video/fused comparison
is possible. The input may also contain the same 12 repeated sentence scripts,
so a transcript-only control and per-script reporting are needed. Keep every
actor's clips and all actor/sentence/emotion/intensity variants in a single
split. The publisher's filename convention exposes actor ID directly.

Ninety-one actors are too few for the provisional 200-group screen, and one
actor split gives weak independent-group uncertainty estimates. The data are
acted affect rather than naturalistic world-state reasoning; any result would
be task-specific and must not be presented as general multimodal Decision
quality. Face and voice recordings are identifiable personal data, and the
reviewed public materials do not settle whether model training and resulting
product use match participants' expectations. These issues prevent automatic
admission even though the source declares permissive database/content
licenses.

## Next gate

Before reconsidering fitting, obtain product-specific rights/ethics review;
freeze a publisher-versioned actor-group split and per-emotion support table;
verify media identity and cross-split separation; define a vote-distribution
target or predeclare majority-vote handling; and register audio-only,
face-only, audiovisual, and transcript-only controls. Do not tune on the
publisher's exposed ratings or present repeated model selection as blind
evaluation. If the 91-group limit remains, report that limit rather than
claiming the provisional group threshold is satisfied.

## Sources

- [Official CREMA-D project page](https://cheyneycomputerscience.github.io/CREMA-D/)
- [Pinned official repository revision](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc)
- [ODbL 1.0 terms](https://opendatacommons.org/licenses/odbl/1-0/)
- [DbCL 1.0 terms](https://opendatacommons.org/licenses/dbcl/1-0/)
