# BSD35K-CS decoded-PCM duplicate closure — 2026-12-05

## Finding

The fixed, stopped Dec 3 acquisition prefix was re-read and decoded after the
review-sample identity check. The candidate has 22,734 completed WAVs and 86
explicit duration exclusions (22,820/28,590 processed IDs). All included files
were checked against the pinned manifest and decoded to canonical PCM identity
(channel count, sample width, sample rate and frame count plus PCM bytes).

| Measure | Result |
|---|---:|
| Completed WAVs / unique decoded PCM identities | 22,734 / 22,719 |
| Duplicate PCM groups / excess rows | 15 / 15 |
| Cross-class duplicate groups | 2 |
| Cross-uploader duplicate groups | 1 |
| Same PCM, different WAV-container bytes | 1 group |
| Review-reserved IDs present in this prefix | 386 of 457 |
| Additional IDs with waveform identical to a review WAV | 0 |

The two cross-class pairs are retained and reported; they were not relabeled or
removed. No final fold assignment exists for this partial corpus, so this audit
does **not** claim that a train/validation leak already occurred. Inspecting the
groups shows the cross-uploader duplicate also shares an exact file SHA, while
the one different-container PCM duplicate belongs to the same uploader. Both
cases would therefore be joined by the prior exact-file-hash/uploader grouping
for this prefix. The additional PCM identity key hardens the validator against
future cases where neither relationship holds; it does not retroactively
change or condemn an existing split.

## Validator correction

The final-corpus validator now computes the canonical decoded-PCM digest while
checking each WAV. Fold grouping unions uploader groups linked by either exact
file SHA-256 or decoded-PCM identity. The validator reports exact-media and
PCM duplicate counts separately and fails closed if any PCM identity spans
folds. This does not alter an existing corpus, cached feature, run, or split;
it changes how a future completed corpus must pass validation before use.

Regression coverage includes a cross-class, cross-uploader pair with identical
decoded samples but different WAV-container bytes. The expected behavior is to
keep the pair in one fold and report it as a PCM duplicate. Current acquisition
remains unadmitted until complete source-group and label-quality gates pass.

## Reproduction pins and artifacts

- Candidate manifest SHA-256:
  `59260374bc8fa8ae76cbd54a7b4b25af51ebcfcee31025a1025a816f19e9f4e2`.
- Review manifest SHA-256:
  `170e2bb40d065a49fcb6faf753c299e0a608cd0a34d02f91274204b4aff93ac1`.
- Frozen 457-ID reservation SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Audit output directory:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-review-media-identity-20261205-attempt-02`.
- `audit.json` SHA-256:
  `8ac426494f5563ce271ac508b14348075a13a9f42de5b3bba93ae1c77d1553ab`.
- `candidate-duplicate-pcm-groups.json` SHA-256:
  `15b74bbe55a1ee96316153d58e76285be320c78549b4e3f8e0a56c46aa9c413b`.
- `expanded-fit-exclusion-ids.txt` SHA-256:
  `84d0a65fc2aeba1fcf4f3b9b073e643d80cf5109a1f5bb28ef6a9b852ec23612`.
- Audio, restricted match groups and run artifacts remain outside Git. No model,
  GPU, sealed evaluation, or paid compute was used.

## Scope limit

The current results close decoded-PCM identity for this 22,734-file prefix
only. Of 28,590 selected IDs, 5,770 remain unprocessed and 86 are explicitly
duration-excluded, leaving 5,856 without completed WAVs in this snapshot. The
other 71 review-reserved IDs are absent from completed WAVs here. The separate
Dec 2 acquisition remains active and was not read by this audit. The human
review sheets are still empty, so taxonomy label validity,
independent-uploader generalization and task usefulness remain unverified.
