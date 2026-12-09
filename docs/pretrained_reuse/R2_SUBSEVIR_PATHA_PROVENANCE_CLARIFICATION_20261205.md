# Sub-SEVIR Path A provenance clarification — 2026-12-05

## Finding

The existing machine receipt
[`subsevir-noaa-grouped-patha-20261201.json`](../../manifests/pretrained_reuse/subsevir-noaa-grouped-patha-20261201.json)
records `source_commit=384a2a90755bdbe3fa086f3b7afffcb2eb71f751`. That commit is
the parent of `adf5c6a78bcf5bb3dd4c5bf79d76b022af2d97e3` and does not contain
the Sub-SEVIR split or fit scripts. The receipt's three experiment scripts and
two audit/split tests do match the file contents at `adf5c6a`; the fit script
SHA-256 is
`cef6581781755e438561e6dc6e13ea13fef6f4e78fbce5b5269907e2b5289aaa`.

The selected checkpoints and result artifacts were written between
2026-11-30 17:38:24Z and 17:39:09Z. Commit `adf5c6a` was created at
2026-12-01 02:47:07 +09:00, about eight minutes after those files. Thus the
fit-code contents are hash-verifiable against that later commit, but the exact
Git HEAD and working-tree state at execution are **UNKNOWN**; the receipt's
`source_commit` field is not a valid exact run-commit identifier.

The receipt's sixth code hash, for
`tests/test_fit_subsevir_source_grouped_patha.py`, matches commit
`778c59faa2bd0a758e748b5369b8f4cc91caa141` (2026-12-01 02:49:28 +09:00), not
`adf5c6a`. That test-file commit postdates the model outputs. The receipt does
not record when the “11 passed” command ran, so the exact test revision and
its timing relative to the fit cannot be established from the receipt.

## Artifact verification

Read-only SHA-256 verification matched all 16 checked external artifacts:

- official SEVIR catalog, prior sub-SEVIR manifest, old split-overlap audit,
  frozen source-group split, and `results.json`;
- frozen DINOv2 feature cache and its metadata;
- satellite, radar, and joint `best.safetensors`, `final.safetensors`, and
  validation-prediction files.

The verification included the expected feature-cache SHA-256
`93b13f70576153c77a019fb1d9583d13d8a419671c6dce1f66973dd465b3c82d`, result
file SHA-256
`f659208e828c43d0721bc891606bac6c87b20288ac1932061fbdfce393c6a918`, and all
per-head checkpoint/prediction hashes in the original receipt. The artifacts
remain intact.

## Interpretation and limits

This is a provenance correction, not a new model evaluation. Do not rerun or
retune on the already selection-exposed validation. The recorded narrow result
remains: on the source-grouped development split, radar alone scored 91.39%
Accuracy and the satellite+radar model scored 91.25%; group-paired uncertainty
did not establish a joint gain over radar. The task is five-minute lightning
presence prediction, not general image/video/audio/text Decision quality.

For strict reproduction, pin the fit script by its verified content hash and
record the exact runtime Git revision in future runs. Do not silently rewrite
the historical receipt; this addendum preserves both its original value and
the audit correction. No dataset, checkpoint, feature cache, prediction,
training run, GPU process, or sealed audit was changed or opened for model
evaluation.
