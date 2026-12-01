# RoboCasa OpenDrawer data preflight (2026-11-30)

## Disposition

This is a plausible **narrow video + state + instruction action-decision
development task**, with real human demonstrations and disjoint source scenes.
It is not yet an admitted multimodal quality benchmark: the output-option
contract is provisional, an instruction-only rule already predicts much of the
action label, action channels are degenerate, and no video/state/model
comparison has been run. The target-human archive has now been opened for
aggregate data-quality screening and is **not blind**; do not use it for
checkpoint selection or claim sealed evaluation.

## Pinned source and local archive receipts

- Upstream repository revision: `e1e5355827e76b937255d252d053017e9a225bbd`
- Registry entries: `pretrain/atomic/OpenDrawer/20250819/lerobot.tar` and
  `target/atomic/OpenDrawer/20250816/lerobot.tar`
- Pinned RoboCasa README declares assets and datasets CC BY 4.0; this does not
  replace auditing third-party asset provenance before redistribution or
  product use.
- `pretrain-human.tar`: 71,343,104 bytes;
  SHA-256 `c2d29d888d8dbff2523f21f2a9611498968d569df395bd5e7c5ebd0b36dee633`.
- `target-human.tar`: 478,965,760 bytes;
  SHA-256 `f89d586e828126a568486e5c3a30c2fe9c91e43d8b18c760969bf850e9e6f005`.
- Both Box downloads were resolved from the pinned registry links, checked for
  the expected `public.boxcloud.com` redirect and byte length, and saved only to
  `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-open-drawer-data-preflight-20261130-attempt-01\`.
  No legacy directory was overwritten. No files were added to Git.

## Archive integrity and split evidence

The tar listings contain only regular files and directories; no absolute,
traversal, link, or device entries were found. The archives contain 102
pretrain-human episodes / 20,488 rows and 514 target-human episodes / 137,431
rows, both at 20 Hz. Each episode has one parquet table and one `ep_meta.json`.
The task descriptions are “Open the left drawer.” and “Open the right drawer.”

The identity key is `(layout_id, style_id)`, matching the repository’s existing
RoboCasa split code. Pretrain has 99 unique scene groups; target has 10, with
zero group overlap. A byte-level audit found 306 unique pretrain MP4s and 1,542
unique target MP4s, with zero within-split duplicates and zero exact
cross-split hashes. Video files were not decoded; perceptual near-duplicates
were not checked. The inspected episode metadata exposes no operator/person ID,
so demonstrator identity independence across archives is UNKNOWN.

A seed-17, 20% scene-group split was frozen for pretrain: 79 train groups / 81
episodes and 20 validation groups / 21 episodes, with zero crossing groups.
The manifest `split_hash` is
`b6fbca040b3d60fb136f22ca606177be8e3a121f175160b0043e203092c9b8be`; its file
SHA-256 is
`0a03ecce77aaabac852aeb60ed8a5bd2cb0467ae882a52c875e3b14d2870a7ea`.
The existing pretrain action-label audit read only train-split parquet; no
stage labels were present. All inspected action/state values were finite and
timestamps were strictly increasing within each episode. The target archive
was separately inspected for these aggregate data-quality facts; it remains
exposed development data.

## Label quality and metadata-only predictability

The action layout has four base-motion channels, one control-mode channel,
three end-effector translation channels, three rotation channels, and a
gripper channel. On 1 Hz training samples, base-motion channels 0–3 were
constant zero and control mode (4) was constant `-1` in all 524 rows. Gripper
(11) had only `-1` / `+1` values (337 / 187 rows); translation and rotation
channels varied. A full-rate source-only scan also found that nearly all
target base-motion values are zero. These degenerate channels must not be
treated as informative continuous targets.

As an exploratory data diagnostic, `action[6]` was mapped to three options
using a ±0.05 deadband: negative-Y, neutral, positive-Y. This threshold was
chosen after inspecting the source action scale; it is **not preregistered**
for a model experiment. A deterministic 5-fold, seed-17 group CV on the frozen
pretrain TRAIN groups (79 scenes / 81 episodes), with no learned model and no
video decoding, gave:

| Metadata-only rule | Episode-equal accuracy | Macro F1 |
| --- | ---: | ---: |
| Global class prior | 31.7% | 16.1% |
| Instruction-only majority class | 69.6% | 53.2% |
| Normalized episode-progress decile | 40.5% | 35.5% |
| Instruction + progress-decile majority | 71.2% | 63.7% |

The instruction names the drawer side, which is strongly associated with
end-effector Y direction. Any Path A Decision trial on this source must compare
against at least the instruction-only and instruction-plus-progress rules, and
must show whether video and proprioception add useful information. These
baselines are only a development diagnostic, not model quality or a product
claim.

## Reproduction artifacts and next gate

External, immutable attempt artifacts are stored beside the archives:

- `download_receipt.json` SHA-256:
  `7769fd22ffc043fa16e71426c93c00a6006c27af003de2f216f101fe350cc695`
- `pretrain-scene-split.json` SHA-256:
  `0a03ecce77aaabac852aeb60ed8a5bd2cb0467ae882a52c875e3b14d2870a7ea`
- `pretrain-train-action-label-audit.json` SHA-256:
  `b5b2cbc1af5f69d4efcc0c46f0fbb2b7275bc7f50d4d0e5b694c0eaa643bf94e`
- `metadata_action_audit.json` SHA-256:
  `99a27fc3692c88d8f2e9e2172a5f81eabbc64da37af0194fb76c6503b9c667ae`
- `video_media_hash_audit.json` SHA-256:
  `d47bcd79175e8d5560a86aba77a036d884121f40aad1718708a92726cbd7e298`
- `metadata_only_baseline_cv_train_split.json` SHA-256:
  `d16a00015cdd88ad6525efa44d33581cdf1a0d904cd43ca78444a4db86316fc3`

No model, feature cache, or GPU was used in this preflight. Before fitting,
freeze an action-option mapping using training data only, include fixed
instruction/time baselines, and establish the exact video/state/text inputs and
modality-removal controls. Use the existing scene-split and train-action audit
scripts; keep this target archive out of selection because its aggregate labels
have already been inspected. Any performance result on it must be reported as
exposed development evidence, not a blind audit.
