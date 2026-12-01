# sub-SEVIR Path A with source-grouped validation — 2026-12-01

## Result and scope

This CPU-only readout experiment tests a narrow task: predict whether lightning is present in the next five-minute target frame from the preceding eight five-minute frames. The frozen DINOv2-small frame representation is held fixed; only linear/LSTM readouts are learned. It is **not** evidence for general world modeling or text, audio, image, and video Decision quality.

Data integrity changed the interpretation of the earlier Path A result. The original split grouped four windows by event ID, but event ID is not always an independent storm identity. A metadata-only join against the official SEVIR catalog found 13 NOAA episode IDs represented in both old train and validation, touching 15 train events and 13 validation events (60 train and 52 validation windows). Therefore, the earlier 89.62% Accuracy remains an observed metric on its original event-ID validation, but it is not an estimate of storm-episode-disjoint generalization. The metadata audit did not read labels or predictions and cannot estimate the effect of these overlaps on the score.

## Data-first split procedure

The source catalog is the official SEVIR `CATALOG.csv` (33,838,047 bytes; SHA-256 `3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57`). It matched all 4,967 event IDs from the frozen sub-SEVIR manifest and exposed five sensor records per event. The original frozen manifest SHA-256 is `3adcaf1713a562772ff44ba0bbf15533c411eb187699b96d0764139745e46b4b`; its train/validation window identity hash is `b83115cac9c48d0e7002bb185e08a6f2bbd281ff34a779c3e038ce8a2a77f632`.

Before inspecting the selected targets, a new source-group assignment was frozen from metadata only:

1. Join events sharing a non-empty NOAA `episode_id`.
2. Also join events when the original catalog sequence time intervals overlap and their `vis` 384-km latitude/longitude bounding boxes intersect. This intentionally conservative proxy reduces nearby-event leakage; it cannot prove meteorological independence for records without NOAA episode IDs.
3. Exclude every connected component touching any previously exposed validation event.
4. Hash-assign the remaining original-train components 80/20 using seed 17.

The assignment starts from 4,967 selected events and forms 2,918 connected components. It excludes 820 components that touch old validation (1,157 old-train events are consequently not reused), leaving 2,098 eligible components. The frozen split contains 1,675 train groups / 2,265 events / 9,032 windows and 423 validation groups / 547 events / 2,184 windows. Train and validation have zero shared group IDs, event IDs, or sample IDs. All selected records came from the original train partition; no old validation IDs are present. The source-group split was frozen at SHA-256 `2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a` before targets were inspected.

Post-freeze target inspection found a 45.04% positive rate in train and 46.34% in validation. The validation split has 423 source groups, not 2,184 independent observations; windows within event/source groups remain correlated. Group bootstrap intervals below use those 423 components. Groups for records without NOAA IDs are still proxy groups, not proven distinct storms.

## Frozen representation and fit

- Encoder: `facebook/dinov2-small`, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`; 22,056,576 frozen parameters; checkpoint SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- Inputs: satellite RGB-like channels `(ir069, ir107, vis)` and radar `(vil, vil, vil)`, using ranges estimated from original training data only. Two frames per example are encoded independently. Cached FP32 features have shape `[54,585, 2, 768]`, file SHA-256 `93b13f70576153c77a019fb1d9583d13d8a419671c6dce1f66973dd465b3c82d`.
- Three newly initialized heads: satellite-only, radar-only, and joint. No previous readout/checkpoint was loaded. Trainable parameters: 215,650 per single-source head; 431,202 for joint. The encoder stayed frozen.
- Seed 17; batch 128; at most 60 epochs; AdamW, learning rate 0.001, weight decay 0.0001, gradient clip 1.0; minimum-validation-NLL selection with `min_delta=1e-4`, patience 10; no fitted calibration.
- The new split was restricted to source-manifest train IDs and checked against the frozen cached split metadata. No sealed audit or publisher test labels were accessed.

## Selected validation metrics

| Readout | Accuracy | NLL | Brier | ECE-15 | Mean confidence | Best epoch / epochs run |
|---|---:|---:|---:|---:|---:|---:|
| Satellite | 85.53% | 0.3462 | 0.2126 | 0.0200 | 0.8608 | 1 / 11 |
| Radar | 91.39% | 0.2463 | 0.1391 | 0.0197 | 0.9163 | 4 / 14 |
| Satellite + radar | 91.25% | 0.2325 | 0.1341 | 0.0131 | 0.9067 | 1 / 11 |

These three heads were compared on the same 2,184 fixed validation IDs. A paired bootstrap over 423 source groups (10,000 replicates, seed 17, percentile 95% interval) found joint minus satellite Accuracy difference `+2.84 to +8.66` percentage points; NLL difference `-0.1550 to -0.0734`; Brier difference `-0.1087 to -0.0493`. Against radar-only, joint Accuracy difference was `-1.65 to +1.28` points, NLL `-0.0384 to +0.0101`, and Brier `-0.0199 to +0.0101`; all include zero. The point estimates do not establish useful joint-modality gain over radar.

Input controls further narrow the interpretation. Zeroing radar changed joint Accuracy from 91.25% to 83.88% and worsened NLL from 0.2325 to 0.4393. Zeroing satellite changed Accuracy to 90.20%, NLL to 0.2962, and ECE-15 to 0.0839; the paired Accuracy interval includes zero, though proper scores worsened. Reversing the two time steps left Accuracy at 91.53%, NLL at 0.2345, and Brier at 0.1353, with paired intervals spanning zero. On this task, the evidence supports radar signal use, does not establish a clear benefit from adding satellite, and does not show that temporal order is necessary.

## Learning behavior, integrity, and cost

Training rolling cross-entropy fell to 0.0784 (satellite), 0.0862 (radar), and 0.0690 (joint). Best epochs were early (1/4/1), while validation NLL at the stopping epoch had worsened to 0.5208/0.3585/0.3428. This is consistent with overfitting and validates the early-stopping selector; rolling training metrics are not a fixed-example generalization gap.

The CPU run took 47.24 seconds total on an Intel Core i7-12700H (14 cores / 20 logical processors), with no GPU use and zero measured VRAM. Best and final checkpoints are distinct files. The selected checkpoint was reloaded before prediction. For each head, all 2,184 prediction IDs exactly match the frozen validation IDs, with no duplicates; each best checkpoint hash matches the result record, and the selected NLL equals the minimum in the saved history. Best-checkpoint SHA-256 values are satellite `5d7b34f707181768df3fc329785bf2fbc77463e4bac90e29b8ad2a83f933d98a`, radar `276658125dbc79ae545aaaededf7d4b6f16e5e58218f17d67de399c88976d619`, and joint `d1bffca33151cfb81b60bd8216d14e557f0507d52d11805a95fadffc406e6855`. Final checkpoint hashes and prediction/history hashes are in the machine-readable manifest and external results file.

## What this means for data and next steps

The old split demonstrated why data provenance and group definition must be audited before architectural conclusions. A modest data-only correction materially changes the claim we can make: the old score cannot answer whether the readout generalizes to unseen storms. On the new validation, the strongest single input is radar, while the joint point estimate is statistically indistinguishable from radar. A much larger model, cross-attention, or an LSTM change is not justified by this evidence.

This remains one curated weather task from one source. The new groups improve storm/event separation but are partly metadata proxies; they do not establish geographic, seasonal, or source-distribution robustness. The next useful work is to secure an independent, rights-cleared source/cohort with task labels and source identity, and to freeze a held-out evaluation before fitting. Do not tune further on this exposed validation. No 95–98% target is claimed, no product model is promoted, and the broader multimodal goal remains open.

## Reproduction artifacts

- Audit and split code: `scripts/pretrained_reuse/audit_subsevir_episode_overlap.py`, `scripts/pretrained_reuse/build_subsevir_source_group_split.py`.
- Fit/evaluation code: `scripts/pretrained_reuse/fit_subsevir_source_grouped_patha.py`.
- Focused CPU tests: the three `tests/test_*subsevir*` modules; 11 passed.
- External run directory: `C:\CodexArtifacts\pretrained-reuse-r2-active\subsevir-patha-source-grouped-v1-attempt-01`.
- External catalog, overlap audit, and frozen split: `C:\CodexArtifacts\pretrained-reuse-r2-active\sevir-catalog-split-overlap-20261201-attempt-01`.
- Exact hashes for source, code, checkpoints, predictions, histories, and metadata: [machine-readable receipt](../../manifests/pretrained_reuse/subsevir-noaa-grouped-patha-20261201.json).
- Official source references: [AWS SEVIR open-data registry](https://registry.opendata.aws/sevir/), [SEVIR paper supplement](https://proceedings.neurips.cc/paper/2020/file/fa78a16157fed00d7a80515818432169-Supplemental.pdf), and [sub-SEVIR tutorial](https://github.com/ai2es/WAF_ML_Tutorial_Part2).
