# FAIR-Play Audio-Visual Source Task Screen (2026-12-09)

## Disposition

`REVIEW_NOT_ADMITTED` for Decision fitting at this stage. FAIR-Play is a
stronger source candidate than a generic audio-video label set because the
authors' original task uses monaural audio together with video to recover
spatial binaural cues. However, the released data has no native typed-choice
labels, and the public split metadata identifies clips rather than performers
or recording groups. Do not train or report a product-quality result from the
official random split. No media or model weights were downloaded or opened.

## Pinned source and rights evidence

- Official repository: <https://github.com/facebookresearch/FAIR-Play>
- Pinned `main` revision: `2666d6caf2d126ae43a84841e94e0c9ae24b3e2d`
  (GitHub API commit date 2021-09-21; repository is archived/read-only).
- Pinned README Git blob: `c9a8b95dd87954e759928183b1356902b1092206`.
- Pinned LICENSE Git blob: `a6d7fd364bcc113164fb923e4eb53ae6fd75cae4`.
- The official README and LICENSE identify CC BY 4.0 for FAIR-Play. The
  inspected paper describes authors' own recordings made with a custom rig
  and 20 volunteers. Individual composition/performer release records are
  not itemized in the inspected public files; keep this as a provenance note,
  not a claim that the dataset's stated license is absent.

The official README reports 1,871 paired audio-video clips, approximately
10 seconds each and 5.2 hours total, captured in one music room. The paper
describes about 20 volunteers performing solo, duet and multiplayer sessions
with multiple instruments. The repository tree at the pinned revision contains
1,871 video LFS pointers and 1,871 binaural-audio LFS pointers. The complete
tree is not truncated; every ID listed by official split 1 has a matching
audio and video path. The official README describes the full repository
payload as approximately 100 GB.

The official README says the repository provides ten random splits. The
split-1 HDF5 indices were obtained from their small public LFS objects only;
the audio/video media objects were not requested. The three index files total
138,985 bytes and match their pinned LFS SHA-256 and byte sizes:

| Split index | Rows | Bytes | LFS SHA-256 |
| --- | ---: | ---: | --- |
| Train | 1,497 | 108,335 | `25aab3aaf2f262db26b1e241f3f71828868e6a1b98e63abd09df888898c9a8a1` |
| Validation | 187 | 15,325 | `1e47693d94f59d1fca5c898e76ad84e32bdb34b9c8b2660d2f3bba701b36dd9d` |
| Test | 187 | 15,325 | `328796e0b4b6de0583497c28135f744b9f699b87046ff53c78eae8d1e5e44bd5` |

All 1,871 clip IDs are unique and pairwise disjoint across train, validation,
and test. The indices contain only audio paths with numeric clip IDs; they
contain no volunteer, performer, session, or scene-group ID. Thus clip-level
non-overlap is verified, while performer/session independence is **UNKNOWN**.
The paper/repository split description does not establish a participant-held-
out split. At the time of this initial screen, the separate PseudoBinaural
five-split metadata had not yet been audited. A follow-up now verifies its
clip-level partition integrity and records the paper's scene-grouping method;
it still does not establish participant-held-out splits. See the
[follow-up audit](R2_FAIRPLAY_PSEUDOBINAURAL_GROUP_SPLIT_AUDIT_20261209.md).

## Task fit and data-quality assessment

The CVPR paper defines MONO2BINAURAL: mix the original left/right channels to
remove spatial cues, then predict binaural audio from the mono signal and a
video frame. It explains that mono audio lacks the original spatial cues and
that the video supplies spatial layout information. This is direct evidence
of cross-modal complementarity for the paper's generation objective. It is
not a native Decision benchmark.

A possible Decision adaptation is a small typed choice over spatial regions
for a dominant audible source, using a mono audio mixture plus video and
deriving supervision from the original binaural channels. That adaptation is
only a hypothesis: the source supplies no verified option set or localization
labels, and sound/music ambiguity may make some rows invalid. Before any fit,
the task needs deterministic target construction, an ambiguity/abstention
rule, performer/session grouping, and fixed audio-only, video-only, joint,
audio/video-shuffle, and visual-flip controls. Its single-room, music-focused
scope would support only a narrow AV spatial-reasoning claim.

The source is therefore promising for a bounded AV complementarity study, but
not admitted for the product Decision training set yet. A follow-up may inspect
a small, rights-cleared media subset only after a defensible group split and
label rule are specified; do not fetch the approximately 100 GB repository.

## Access and computation

Only the official README/License revision, Git tree metadata, and the three
small split-index objects were accessed. The index files are stored outside
Git at
`C:/CodexArtifacts/fairplay-metadata-screen-20261209-attempt-01/`. No audio,
video, annotations from other splits, model, GPU, or sealed audit was used.
Index inspection used Python 3.11 and an isolated `h5py==3.15.1` tool
environment; it changed no repository dependency. Paid compute: $0.

## References

- [Official FAIR-Play repository](https://github.com/facebookresearch/FAIR-Play)
- [Gao and Grauman, “2.5D Visual Sound,” CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Gao_2.5D_Visual_Sound_CVPR_2019_paper.pdf)
