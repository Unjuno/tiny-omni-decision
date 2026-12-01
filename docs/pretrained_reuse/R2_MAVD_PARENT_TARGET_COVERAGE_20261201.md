# MAVD target coverage by parent recording — 2026-12-01

## Purpose and scope

This is a data-coverage follow-up to the fixed MAVD shared-latent pilot. It
re-aggregates only the already used `joint_single` prediction ledger's target
and source-ID fields. Prediction values and model scores are ignored. It does
not fit a model, choose a checkpoint, change the frozen corpus, or access the
publisher test labels or any sealed audit.

The clip-ID rule already used by the extraction pipeline maps
`<location>_<recording>_<clip-index>` to the parent recording. The audit
therefore counts independent parent recordings rather than treating 540
ten-second windows as 540 independent sources. Site IDs are those frozen in the
existing four-site evaluation. The same exposed-development and unknown
overlap limitations documented by the pilot still apply.

## Results

| Candidate | Positive clips / 540 | Parent recordings with positives / 19 | Parent recordings with zero positives |
| --- | ---: | ---: | ---: |
| Car | 350 | 19 | 0 |
| Bus | 96 | 17 | 2 |
| Motorbike | 60 | 16 | 3 |
| Truck | 18 | 9 | 10 |

Truck positives are particularly concentrated. One held-out site contains six
parent recordings and 175 clips, but **zero truck-positive clips**. The other
three sites contain 10, 4, and 4 truck-positive clips, respectively. Thus one
of the four site folds cannot measure truck-positive recall at all; low truck
error or high Accuracy there is not evidence of positive-class recognition.
The dataset's nominal 2,160 binary decisions conceal only 19 parent recordings,
four sites, and nine parent recordings with any truck-positive target.

The complete per-site counts are in
[`mavd-parent-target-coverage-20261201.json`](../../manifests/pretrained_reuse/mavd-parent-target-coverage-20261201.json).

## Reproduction and integrity

```powershell
python scripts/pretrained_reuse/audit_mavd_parent_coverage.py `
  C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-shared-latent-fit-20261201-attempt-02\predictions.jsonl `
  --condition joint_single `
  --output manifests/pretrained_reuse/mavd-parent-target-coverage-20261201.json
pytest -q tests/test_audit_mavd_parent_coverage.py
```

The input predictions ledger SHA-256 is
`6bab6e27e37e6bb3a1c6aec83f087961b526db9934c15b48150907fade497718`.
The JSON receipt also records the audit-script SHA-256. The output is a
label/source-coverage summary only; it intentionally includes no prediction
metrics.

## Data decision

This audit confirms that additional examples must be acquired as new,
rights-cleared parent recordings, with intentional coverage of rare positive
classes and more independent sites. Re-splitting the existing 19 recordings
cannot create the missing independent evidence. Do not address the gap by
duplicating clips, resampling them as new data, or changing class definitions.
The shared-latent pilot remains a narrow exposed development diagnostic, not a
product-quality result. More model-capacity or auxiliary-loss experiments on
this corpus are not justified until a stronger source cohort and label
coverage are available.
