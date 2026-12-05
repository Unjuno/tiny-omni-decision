# R1 CROMA Runtime and TreeSatAI Pretraining-Exposure Screen — 2026-12-06

## Decision

**CROMA passes a pinned CPU loading/forward smoke, but is not admitted as the integrated Omni encoder or as a TreeSatAI quality candidate.** Its 194,365,440 parameters leave only 5.63M under the provisional 200M pre-quantization ceiling for every other resident encoder, lens, fusion block, and Decision readout. Its FP32 base checkpoint alone is 777,563,846 bytes. The data screen also finds material *possible geographic pretraining exposure* for the proposed TreeSatAI training rows. That is a reason to resolve data provenance before fitting or calling a holdout independent, not proof of identical pixels or leakage.

This is one sensor-focused R1 audit. It is not a Decision accuracy result and does not satisfy text, image, audio, video, synchronized fusion, calibration, post-quantization, or product gates. The 95–98% target is unchanged.

## Pinned model, rights, and artifact

- Model: [`antofuller/CROMA`](https://huggingface.co/antofuller/CROMA/tree/0dd28e3d633bd6715856ae9890e8c49360040598), Hub revision `0dd28e3d633bd6715856ae9890e8c49360040598`; the pinned model card declares MIT.
- Official implementation: [`antofuller/CROMA`](https://github.com/antofuller/CROMA/tree/59505a6bcadbf36ba20767270154bf9f3067c5e7), source `use_croma.py` SHA-256 `a38567beed29eb08108a47cdc97fe98aec50fd4be0bd98a5266bcd18aafb7c5b`; the repository LICENSE at that revision is MIT.
- Base checkpoint: `CROMA_base.pt`, 777,563,846 bytes, SHA-256 `0238d814b53108f3574bf1ea240e38a0a6edd46173816d9a6962070561893b63`.
- Loaded resident model parameter count: **194,365,440** (all frozen; FP32 checkpoint). The checkpoint includes S1 encoder, S2 encoder, joint encoder, and their GAP feed-forward modules. CROMA is a Sentinel-1/Sentinel-2 remote-sensing model; it is not a general RGB/video/audio/text encoder.
- CROMA's paper states it pretrains on SSL4EO paired Sentinel-1/2 samples spanning 250,000 locations, four seasonal observations per location, with 2.64 km × 2.64 km source patches ([NeurIPS 2023 paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/11822e84689e631615199db3b75cd0e4-Paper-Conference.pdf)). The model/implementation license does not settle rights or provenance of source imagery or downstream datasets.

## Runtime verification

Artifact directory: `D:\CodexArtifacts\pretrained-reuse-r1-croma-20261206-attempt01\` (kept outside Git). `cpu_forward_smoke.py` loaded the exact base checkpoint with `weights_only=True` and `mmap=True`, set `CUDA_VISIBLE_DEVICES=""`, froze every parameter, and ran one synthetic shape-valid input pair on CPU:

| Measurement | Result |
|---|---:|
| Python / PyTorch / einops | 3.11.9 / 2.6.0+cu124 / 0.8.1 |
| Device | CPU; CUDA hidden |
| CPU / RAM | Intel Core i7-12700H / 31.7 GiB installed |
| Input | SAR `[1,2,120,120]`, optical `[1,12,120,120]` |
| Load / forward | 1.260 s / 1.778 s |
| Process RSS sampled after forward (not peak) | 2,060,394,496 bytes |
| Outputs | finite SAR, optical, joint encodings `[1,225,768]`; each GAP `[1,768]` |
| Parameters frozen | yes |

This verifies a CPU forward only. It does not measure GPU memory, real media preprocessing, end-to-end Decision latency, save/reload parity, or task quality. The official source expected `einops`; version 0.8.1 was placed only in the external attempt's local vendor directory. No project environment was upgraded.

## TreeSatAI / SSL4EO metadata proximity audit

The TreeSatAI source gate is still `SCREENED_NOT_ADMITTED_FOR_FIT`; see the contemporaneous [train metadata/task screen at commit `a23f9fdfe142885e3a60bdb8af5b5fee22f77d57`](https://github.com/Unjuno/tiny-omni-decision/blob/a23f9fdfe142885e3a60bdb8af5b5fee22f77d57/docs/pretrained_reuse/R2_TREESATAI_TRAIN_METADATA_SCREEN_20261206.md). This follow-up only tests geographic proximity between TreeSatAI TRAIN point metadata and the public SSL4EO-S12 center-coordinate list. It does not open media, `labels.zip`, `test_filenames.lst`, or test feature properties; the shared GeoJSON container was scanned to identify TRAIN features, and only TRAIN feature objects were JSON-decoded.

The script rejected input-hash mismatches before counting. Inputs and SHA-256:

- TreeSatAI `train_filenames.lst`: `6c4db86a1a30498b3f59681e1fdb2a2a5c0c57e974434ff8a1bc7010ef3d1501`.
- TreeSatAI `geojson.zip`: `c73d6143a2e635fb673924aea7015260c8ee00c5864da7a5a6702392f5c5d4d9`.
- SSL4EO-S12 center coordinates: `e9e5e5d3d7ba977efbc19785cb5362aee412d9c66a3864ef0fae524c5d1a94f5`; source repository commit `74edfa584208e65a209c6f56e46fbc230f82ecd1`.
- CROMA checkpoint and model revision: hashes above.

From **45,337 distinct TreeSatAI TRAIN rows**, the local-projection 500m-grid screen found:

| Proximity to an SSL4EO center | TRAIN rows | Fraction |
|---|---:|---:|
| within ±1.32 km on each axis (possible overlap with a 2.64 km square) | 4,349 | 9.59% |
| within 1.32 km Euclidean | 3,537 | 7.80% |
| within 1.868 km Euclidean (half-diagonal of the square) | 6,631 | 14.63% |

The geometry conversion is inverse UTM zone 32N (EPSG:25832) to WGS84 followed by a local equidistant approximation centered at the TRAIN mean latitude. For candidate center enumeration, the projected TRAIN bounding box was expanded by 111.2 km on each axis; each reported overlap threshold is at most 1.868 km, so the expansion covers all nearby-center candidates. Counts are row-level any-hit counts; duplicate coordinates are evaluated once and weighted by row count. These are conservative *candidate exposure* indicators. A nearby center does not show that the CROMA pretraining crop used the same acquisition, date, pixels, or processing; conversely, center coordinates alone cannot establish zero overlap.

TreeSatAI publisher metadata labels include species/age and synchronized aerial/S1/S2 imagery. The dataset's declared CC BY 4.0 terms do not by themselves establish rights for every underlying aerial image. Before any fit or independent-quality claim, resolve underlying imagery rights, map TreeSatAI tiles to SSL4EO source tile/time identities, and create source/site-disjoint folds that account for possible pretraining exposure. Do not remove exposed rows selectively after seeing model scores.

## Next gate

1. Keep CROMA as a technically verified, domain-specific sensor representation; do not add the full 194.4M stack to the Omni runtime under the current total-parameter target.
2. Keep TreeSatAI unadmitted for fitting/quality selection until source rights and pretraining-tile/time overlap are resolved. Preserve all 45,337 train rows and this metadata screen; do not tune or filter based on candidate performance.
3. Prioritize a task/source with independently grouped, licensed, representative inputs before comparing additional heads, ensembles, or cross-attention. The existing RoboCasa branch/loss comparisons already show that extra outputs do not compensate for weak/biased labels or limited groups.
4. No training, GPU work, sealed-audit access, data deletion, or legacy-artifact modification occurred in this screen.

## Reproduction records

- Smoke outputs and exact dependency/source files: external `D:\CodexArtifacts\pretrained-reuse-r1-croma-20261206-attempt01\cpu-forward-result.json` and `source/`.
- Geospatial screen output: external `treesatai_ssl4eo_pretrain_overlap_screen_v2.json`; script `treesatai_ssl4eo_pretrain_overlap_screen_v2_optimized.py` (SHA-256 `08fca14dc960c2f74f799dbfa2c922351d1ef04854190efa401c26daca351514`). The JSON receipt alongside this report preserves input hashes and row counts; no checkpoint or media is added to Git.
- No model fitting, task evaluation, optimizer step, GPU, cloud compute, or paid resource was used.

