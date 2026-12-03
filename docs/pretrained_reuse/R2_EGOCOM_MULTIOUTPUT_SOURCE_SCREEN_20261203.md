# EgoCom multi-output Decision source screen — 2026-12-03

## Disposition

`REVIEW_NOT_ADMITTED_FOR_FITTING`. EgoCom is a strong *task-fit lead* for a narrow audiovisual temporal Decision study, but the available evidence does not clear the independent-group or data-rights gates. No dataset archive, media, transcript CSV, split metadata, feature archive, or model weights were downloaded or opened. No training, inference, or GPU run was performed. Do not treat this screen as a benchmark result or an approved product dataset.

## Pinned source evidence

- Official repository: `facebookresearch/EgoCom-Dataset`, `main` at `67f439fcb306acdcfcb8597e2acdf1c3afb8f684` (queried 2026-12-03).
- Repository README SHA-256: `E2D72195C2FAC4228F326ACD5EFAE6F684C392D66A1FE541D19CF6777300711C`.
- Repository LICENSE SHA-256: `C0EEC69EA22D27479787957C7524F10B85A56395B7869216D4CD9EDD940D7E54`.
- Snapshots are documentation only, stored outside the repository under `D:/CodexArtifacts/pretrained-reuse-r2-local/egocom-source-screen-20261203/`.
- Official README describes 38.5 hours, 175 videos, 39 conversations, 34 speakers, synchronized egocentric video and stereo audio, and human-created word timestamps/speaker labels. It identifies turn-taking and multi-speaker transcription as example tasks and names per-video train/validation/test fields. This is publisher-described scope; the actual split/group metadata was not opened or verified.

## Rights and privacy gate

The official README calls the dataset release “modified MIT,” while the repository LICENSE is standard MIT text explicitly describing a software license. A separate MIT publication record labels the *publication* CC BY 4.0; that record does not by itself establish the grant for raw human video, audio, transcripts, or derived identity-linked representations. The current official evidence is therefore ambiguous about model training, commercial use, redistribution, and derivative features. Participant consent scope for model training and release is also not established by this screen. No data access or fitting until the dataset owner clarifies the data-specific grant and consent scope in writing.

## Data and task fit

This source matches the user's multi-output idea better than a generic image-caption corpus: temporal audio/video/text signals support turn-taking decisions, speech-onset prediction, and transcript-related supervision. A bounded study could use a shared temporal state with:

1. A primary supplied-option Decision output such as “current speaker continues” vs “another speaker takes the turn,” with a predeclared prediction horizon.
2. An auxiliary speech-onset or next-speaker objective only if its timestamps and labels are independently verified and all inputs are cut off at the prediction time.
3. Optional transcript loss only as a training auxiliary; it is not required in the deployed JSON Decision path and should not justify adding a large generation decoder to the runtime package.

A useful comparison would hold frozen features and data fixed, then compare single-task late fusion, multi-output late fusion, and multi-output cross-attention/shared temporal fusion. Include query/text-only, audio-only, video-only, and AV controls; preserve conversation/session groups; report per-task NLL/Brier/ECE and group-bootstrap uncertainty. Use per-task masks and normalize losses by observed labels. Inspect per-loss shared-gradient norms/cosines; only consider gradient surgery if repeated, materially harmful conflicts are measured. These are design conditions, not results.

The 39 conversations are below the repository's provisional 200-independent-group screen. The 34 speakers may recur across conversations, so even conversation-held-out evaluation may not test unseen-speaker generalization. Published train/validation/test flags do not prove conversation- or speaker-disjointness. The task is also conversational turn-taking, not a general text/image/audio/video/sensor decision benchmark. The listed 240p video archive alone is approximately 9.5 GB, before features or working copies.

## What the existing project evidence says about the architecture idea

The existing RoboCasa multi-output fit is the closest project experiment, but it is not a positive justification for immediately adding branches:

- The cross-attention multi-output arm did not consistently beat the matched action-only model; its future-video target mostly lost to a persistence baseline.
- A post-hoc diagnostic over five recorded minibatch snapshots found weak average pairwise gradient alignment (mean cosine `0.0130`), with a recurring future-state/stage conflict in four of five snapshots. The stage-loss shared-gradient norm fell from `2.4615` at epoch 1 to `0.0014` at epoch 30. This is sparse diagnostic evidence, not a broad claim of gradient pathology.
- A pooled Y-direction Decision label was constant neutral for all 1,698 NavigateKitchen training rows, allowing a 100% task-identity/majority baseline. That target must not be reused as a general action objective.

Together these show that distinct losses can create different pressures, but they do not guarantee useful specialization or better decisions. Correct target semantics and independent data groups come first. PCGrad, generic output-generation branches, and closed-loop action feedback are not justified by the current evidence.

## Decision and next gate

Do not acquire EgoCom or start a fit. First obtain data-specific licensing/consent clarification and perform a metadata-only audit of conversation/speaker overlap and event support if access is authorized. Then decide whether a 39-conversation pilot is worth doing despite its low power. If admitted, freeze an explicitly narrow turn-taking task and compare the small auxiliary-output design against the matched primary-task control. Do not use its exposed publisher test split for iterative selection.

This is a candidate screen only. No new dataset is admitted, and R2's broad multimodal quality gate remains open.

## Sources

- [Official EgoCom repository README and dataset description](https://github.com/facebookresearch/EgoCom-Dataset/tree/67f439fcb306acdcfcb8597e2acdf1c3afb8f684)
- [Official repository LICENSE at the pinned revision](https://github.com/facebookresearch/EgoCom-Dataset/blob/67f439fcb306acdcfcb8597e2acdf1c3afb8f684/LICENSE)
- [MIT DSpace publication record](https://dspace.mit.edu/entities/publication/2965fafd-4391-4d81-b883-a5117fa4c6fb)
- Existing project evidence: `docs/pretrained_reuse/R2_HHCD_MULTIOUTPUT_SOURCE_SCREEN_20261203.md`, `R2_ROBOCASA_MULTITASK_GRADIENT_DIAGNOSTIC_20261201.md`, and `R2_ROBOCASA_ACTION_OPTION_TASK_SEMANTICS_20261201.md`.
