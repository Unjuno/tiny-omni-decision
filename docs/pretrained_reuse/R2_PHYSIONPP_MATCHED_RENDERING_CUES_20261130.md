# Physion++ matched rendering-cue screen — 2026-11-30

## Scope

This is a descriptive, CPU-only screen of the existing 652-row Physion++ train split. It compares 75 fixed No/Yes pairs selected before this analysis, each matched on the recorded scenario and source factors. It samples 32 uniformly spaced frames from each of 150 videos and measures simple luminance, saturation, clipping, spatial-gradient and temporal-difference summaries. It does not train or evaluate a model, open validation/test data, or estimate label correctness.

The train manifest SHA-256 is `0de1bbbb1cc54000936c1771ea54e375c214fedda36734536f31a44c4f64932b`; the fixed pair manifest SHA-256 is `a22fa791b05559dea1e2dcdd91dac687db07e48b9965b6a8fc82d955feb17293`. Each of the 150 media files was SHA-256 checked against the train manifest before decoding. Exact frame counts were verified, and no non-train records were admitted by the audit code. No GPU or model checkpoint was loaded.

Measured runtime environment: Windows 10 build 26300, Python 3.11.9, PyAV 18.1.0 / FFmpeg libavcodec 62.28.102 and libavformat 62.12.102, NumPy 2.4.6. The audit took about 40 seconds wall time. No package was installed or upgraded.

## Results

Pair differences below are `Yes minus No`. The distributions are descriptive; no p-values or independent-sample confidence intervals are reported because pairs may share simulator asset groups.

| Feature | Mean difference | Median difference | Pairs Yes > No | Absolute difference > 0.01 |
|---|---:|---:|---:|---:|
| Mean luminance | -0.0031 | -0.0038 | 37.3% | 66.7% |
| Luminance spatial standard deviation | -0.0015 | -0.0024 | 44.0% | 48.0% |
| Mean saturation | +0.0038 | +0.0025 | 58.7% | 36.0% |
| Near-black pixel fraction | ~0.0000 | 0.0000 | 36.0% | 0.0% |
| Near-white pixel fraction | ~0.0000 | 0.0000 | 4.0% | 0.0% |
| Mean spatial gradient | ~0.0000 | ~0.0000 | 50.7% | 0.0% |
| Mean adjacent-sample luminance delta | -0.0001 | -0.0001 | 46.7% | 1.3% |
| Temporal changed-pixel fraction | +0.0013 | +0.0002 | 56.0% | 24.0% |

The small pooled mean differences do not imply that individual matched clips look similar: 66.7% of pairs differ by more than 0.01 in mean luminance, and 48.0% differ by more than 0.01 in spatial luminance variation. Simple temporal-difference measures are generally closer between pair sides. These measurements use coarse global summaries and cannot identify which visual differences are meaningful, visible to a human, caused by the physical outcome, or exploitable by a learned model.

## Interpretation

Recorded-factor matching does not eliminate substantial low-level appearance variation within these selected pairs. It remains unknown whether those differences are nuisance rendering variation, unrecorded initial-state changes that validly determine contact, or label-correlated shortcuts. This screen is a reason to finish the predeclared blinded human observability review and inspect the exact pairs at full resolution; it is not evidence that the labels are wrong or that the task is impossible.

Keep Physion++ train-only and development-only. Do not change frame count, train a new model, relabel examples, or claim OOD or product quality from this screen. A reviewer should judge whether the official target-contact event can be determined from each full clip, with an explicit uncertain option, and the frozen responses should be hash-locked before any label join.

## Reproduction

Command:

```powershell
python -m scripts.audit_physionpp_matched_rendering_cues `
  --train-manifest C:/CodexArtifacts/tqpp/fullclip-v1/train.jsonl `
  --pair-manifest C:/CodexArtifacts/pretrained-reuse-r2-local/physionpp-train-data-audit-20261128-attempt-06/visual-review-pairs.jsonl `
  --corpus-root C:/CodexArtifacts/tqpp/fullclip-v1 `
  --output C:/CodexArtifacts/pretrained-reuse-r2-local/physionpp-matched-rendering-cues-20261130-attempt-02
```

The script refuses inputs that differ from the pinned train/pair hashes unless the explicit noncanonical override is provided. Output directory: `C:\CodexArtifacts\pretrained-reuse-r2-local\physionpp-matched-rendering-cues-20261130-attempt-02`. Attempt 01 is preserved; attempt 02 additionally validates each matched pair's exact source factors before decoding.

- `audit-report.json` SHA-256: `5a1859bb75c9d9f5a3c3ed6e25c8a3e1f6a05cad099701122e1a79127a48aaba`
- `pair-deltas.jsonl` SHA-256: `7052ffd5a580dbb3d8cd7ee42b74ae739c7dbb07e43157d0a3cd5cc865894bd8`
- Script SHA-256: `55e0169856fb55892e465a5d0522bbbfd948ee004c06943e3c2ca99977b17bca`
