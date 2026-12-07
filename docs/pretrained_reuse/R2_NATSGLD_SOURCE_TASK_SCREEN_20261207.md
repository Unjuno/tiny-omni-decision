# NatSGLD source and task screen — 2026-12-07

## Decision

**REVIEW_NOT_ADMITTED.** NatSGLD is a promising, narrowly scoped speech-plus-gesture Decision source: commands are paired with a ground-truth Linear Temporal Logic (LTL) interpretation, and repository metadata contains participant and command/session identifiers. It is not admitted for fitting or product-directed use because the publisher website limits the dataset to non-commercial/research use and says commercial licensing requires separate contact, while the repository's MIT license file is for the repository software and does not settle the dataset/media scope. No license was accepted and no maintainer was contacted.

This source may support a task such as selecting/interpreting a robot action from speech plus gesture. It does not establish general text/image/audio/video capability, and the benchmark should not be represented as such.

## Pinned source and files

- Repository: <https://github.com/sneheshs/natsgld>
- Branch tip audited: `main` at `5c4b50eb857db2c854ea8c90c627756004fb6f98` (read-only `git ls-remote`, 2026-12-07).
- Official project page: <https://www.snehesh.com/natsgld/>
- `README.md`: Git blob `9234b678876c16ef49c3c9087a60e7ec36168321`, 14,672 bytes.
- `LICENSE`: Git blob `315c2c7fd0f3673f5e5ae05b59d7257bc52bb1c7`, 1,073 bytes.
- `data/natsgld_metadata_v1.1.csv`: Git blob `5476664c6f0ab58f6a75ed7bd28c53fc8ff6965d`, 112,529 bytes.
- `data/states_and_features/natsgld_LTL_v1.0_sample.npz`: Git blob `30dbd48108831a48d743a5d1e8a37e8a64658aea`, 13,335,154 bytes.
- `data/states_and_features/natsgld_states_and_features_v1.0_sample.npz`: Git blob `0adae5afbf6f13d002a3ac3fd9df5b4b40f6b944`, 9,359,696 bytes.

The README describes participant-view recordings with 44 kHz audio and 30 fps video, plus experiment, room, and robot-egocentric views. Its feature schema includes speech, gesture keypoints, LTL, ground-truth action, and ground-truth object. The README's documented LTL sample has 734 rows. The pinned tree has 1,204 metadata rows from 18 participant IDs and 1,204 listed MP4 files totaling 996,824,257 bytes (0.928 GiB decimal conversion shown as GiB by the audit script; this is repository inventory, not a full external archive estimate). The publisher website describes each command as paired with a demonstration trajectory and LTL interpretation.

## Data and split risks

- The metadata CSV was fetched from the pinned raw URL into memory to count rows and participant IDs; it was not saved to disk. No video or NPZ sample was downloaded, and no model, GPU, or training run was used.
- 18 participant IDs make a participant-disjoint split structurally plausible, but no official train/validation/test split files were found in the pinned repository tree. The split must be designed at participant level and audited before any fitting; command-level random splitting would risk identity leakage.
- README examples describe command, speech, gesture, task, and robot-action annotations. The requested product task and label mapping still need a fixed protocol; the 734-row LTL sample is not itself evidence of broad Decision accuracy.
- The website says research/non-commercial use and asks for separate commercial licensing. The repository carries an MIT license file, but its scope over the human recordings, annotations, and third-party rights is not clarified. Treat this as a rights gate, not a legal conclusion.
- Human audio/video and gesture recordings are present. The task screen did not inspect individual media or annotation content beyond public documentation and aggregate metadata counts.

## Reproduction and limits

Read-only commands used:

```powershell
git ls-remote https://github.com/sneheshs/natsgld.git refs/heads/main
Invoke-RestMethod https://api.github.com/repos/sneheshs/natsgld/git/trees/5c4b50eb857db2c854ea8c90c627756004fb6f98?recursive=1
```

The 1,204-row / 18-participant metadata count was computed from the pinned raw CSV in memory. Repository file inventory reported 1,204 `data/videos/*.mp4` blobs and their byte total. No external license clarification or split audit exists yet.

## Gate to reconsider

Reconsider only after the dataset/media license scope is explicitly compatible with the intended product use, a participant-disjoint split and label mapping are frozen, and modality/label availability is verified without opening a held-out audit set. Until then, do not download the full media corpus, fit a model on it, or treat this source as an admitted training source.

