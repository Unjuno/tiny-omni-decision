# R2 FAIR-Play synchronized audio/video source screen — 2026-12-07

## Decision

`PROMISING_NARROW_AV_AUXILIARY_TASK; REVIEW_NOT_ADMITTED_FOR_FIT`.

FAIR-Play is a comparatively clean synchronized-media lead: the authors say
they collected it with their own camera/binaural-microphone rig, and its pinned
official GitHub release declares CC BY 4.0. The paper reports 20 volunteer
performers and a single music room, while the official README describes ten
random splits and points to a separate repository for five splits with less
scene overlap. The available metadata does not establish performer- or
recording-session-disjoint groups, participant consent scope, or a calibrated
Decision target. It is not admitted for training or quality evaluation.

This screen did not load a model, use the GPU, or download any video/audio
payload. It fetched only Git metadata/LFS pointers and the official split-index
files (30 small HDF5 files, 1,389,850 bytes total). The split HDF5 contents were
not parsed. No new dataset task, negative-pair policy, or quality claim has
been fixed.

## Pinned source and data shape

- Official repository commit: `2666d6caf2d126ae43a84841e94e0c9ae24b3e2d`
- Repository tree: `3e6aea6f60a5aa5e195968d720e34dbbaa39c680`
- README SHA-256: `3affa2d4e20ccf9e317de36a30462d88e172f1a1d470b85acf23464f37af4281`
- LICENSE SHA-256: `c3341933bf1db40042f3bb38b4746fc16ea59936cb2c18f65215e8d007ea3048`
- `.gitattributes` SHA-256: `86be8ea2fe783b78c0d4985a50605634686843ddaf11aead4b48aed99356fe18`
- Local metadata manifest SHA-256:
  `74d561568a42e1ae63ce5198472f9cbafbc92499d5011f9207bec4179901d41e`

The official README reports 1,871 roughly aligned video/binaural-audio pairs.
Pointer sizes in the pinned repository give 103,008,339,530 video bytes and
3,592,444,434 audio bytes (99.28 GiB total); all 3,742 media files have unique
LFS object IDs. Nothing from these media payloads was fetched. The 30 official
split HDF5 files were fetched selectively and are individually hashed in the
external metadata manifest at
`D:\CodexArtifacts\pretrained-reuse-r2-local\fair-play-source-screen-20261207-attempt-01\fair-play-metadata-manifest.json`.

At the observed D: free space of 40.85 GiB, preserving the repository's 20 GiB
reserve would leave room for at most about 392 average-sized raw pairs before
filesystem/working-copy overhead. This is only a capacity estimate; no media
subset has been selected or acquired.

## Data-quality and task assessment

The source is relevant to synchronized audio/video and temporal spatial
reasoning. Its original task predicts binaural audio from mono audio plus
video, and studies audio-visual source separation. These are useful auxiliary
representation tasks, but the release does not provide supplied-choice
Decision labels. A binary “does this audio match this video?” target would be
newly constructed supervision; it would need hard negatives, source grouping,
and controls to rule out simple instrument, performer, or recording-context
shortcuts.

The paper describes 20 performers, one room, and solo/duet/multi-player
performances. That is useful group information but also a narrow environmental
support ceiling. The ten official splits are explicitly random. The project
README points to five third-party “PseudoBinaural” splits for reduced scene
overlap, but their exact grouping, item coverage, and separation from the
official files have not been verified. The 30 official split-index files are
hash-pinned but unparsed, so no zero-overlap claim is made.

The dataset repository declares CC BY 4.0 for FAIR-Play. The paper confirms
volunteer performances and the source says the authors collected the data;
neither artifact examined here states the scope of individual participant or
music-performance permissions. Rights and participant-use scope therefore
remain `UNKNOWN` for product-directed model fitting.

## Admission gates

Keep FAIR-Play `REVIEW_NOT_ADMITTED` until all of the following are resolved:

1. Review the exact consent/performance-use scope or otherwise establish a
   rights-cleared path for the media and derived model use.
2. Parse the pinned official and candidate alternate split indexes; report
   counts by performer, session, scene, and clip, and verify all such groups
   are held out as required.
3. Choose a Decision-compatible target whose labels can be verified from the
   paired streams, and freeze its hard-negative construction before fitting.
4. Establish enough independent groups after a storage-bounded subset is
   selected; do not equate 1,871 clips with independent examples.
5. Predeclare audio-only, video-only, paired, shuffled/stale-input, and
   calibration controls before any model fit or evaluation.

No cross-attention, ensemble, recurrent branch, or additional output head is
justified by this source screen alone. If admitted later, first compare frozen
pretrained audio/video features with a small typed-probability readout on the
same group-disjoint examples.

## Primary sources

- [Official FAIR-Play repository at pinned commit](https://github.com/facebookresearch/FAIR-Play/tree/2666d6caf2d126ae43a84841e94e0c9ae24b3e2d)
- [Pinned README](https://github.com/facebookresearch/FAIR-Play/blob/2666d6caf2d126ae43a84841e94e0c9ae24b3e2d/README.md)
- [Pinned CC BY 4.0 license](https://github.com/facebookresearch/FAIR-Play/blob/2666d6caf2d126ae43a84841e94e0c9ae24b3e2d/LICENSE)
- [UT Austin / FAIR project page](https://vision.cs.utexas.edu/projects/2.5D_visual_sound/)
- [2.5D Visual Sound paper, v4](https://arxiv.org/abs/1812.04204v4)
- [PseudoBinaural split reference](https://github.com/SheldonTsui/PseudoBinaural_CVPR2021)
