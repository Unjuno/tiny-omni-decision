# Wake Egocentric 100h access recheck — 2026-12-08

## Result

`ACCESS_GATE_CONFIRMED; NOT_ADMITTED_FOR_QUALITY_FIT`.

The prior screen recorded a conflict: the pinned README says the dataset is public and requires no account, while Hugging Face repository metadata reports `gated: auto`. An unauthenticated HTTP `HEAD` recheck against the pinned revision returned **401 Unauthorized** for six metadata objects: `meta/episodes/chunk-000/file-000.parquet`, `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `wake-delivery.json`, and `SHA256SUMS`. No response body or dataset payload was downloaded. This confirms that those files are not anonymously accessible through the pinned `resolve` routes; it does not establish that account authorization is impossible.

The source remains a poor fit for the proposed multi-output quality experiment even if access is later granted: the public card reports 926 episodes (below the provisional 1,000-example floor), 448 contributors but no verified contributor-disjoint validation split, video+IMU only, no audio, no hand tracking, and zero-filled `observation.state`/`action` fields. It is a human demonstration video collection, not measured robot action supervision or a calibrated supplied-option Decision benchmark. The full delivery is reported as 491 GiB. Do not request access or acquire the large export for the current task on these public facts alone.

## Recheck provenance

- Repository: `wake-inc/egocentric-100h`.
- Pinned revision: `35923b0fc580096905f7df16ee4359b37008965c`.
- Public card claims Apache-2.0 and direct, account-free download; pinned API metadata reports `gated: auto`.
- Recheck time: `2026-12-08 01:17 UTC`.
- Method: unauthenticated HTTP `HEAD`, no redirect following, against the six revision-specific `resolve` URLs listed above.
- Each request returned HTTP 401. No authentication was attempted; no personal details were submitted and no license terms were accepted.
- No Parquet rows, labels, video, sensor values, model, evaluation split, or sealed audit were read. No model/GPU/training/evaluation was run.

## Decision

Keep the source `REVIEW / NOT_ADMITTED`. The public metadata does not support the desired training/evaluation task, and access is not anonymous despite the README statement. Reconsider only if the user independently approves access and a metadata-only audit verifies an affordable, rights-compatible, grouped task with reliable targets. Do not mistake 448 contributors or 10.8M frames for 448 independent labeled Decision cases.

## References

- [Pinned public card](https://huggingface.co/datasets/wake-inc/egocentric-100h/tree/35923b0fc580096905f7df16ee4359b37008965c)
- [Prior source/task screen](R2_WAKE_EGOCENTRIC_100H_SOURCE_TASK_SCREEN_20261207.md)