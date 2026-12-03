# BSD35k-CS partial media integrity and data-quality audit — 2026-12-03

## Disposition

The allowlisted acquisition remains **in progress and not admitted for fitting**. This audit verified a stable completed prefix and its media bytes; it did not certify the full selection, labels, duplicate decisions, or a train/validation split. The live acquisition process was not changed.

## Acquisition state

- Attempt: `bsd35kcs-audio-allowlisted-train-20261202-attempt-07`, resumed from attempt 06.
- Pinned publisher archive MD5: `d47968c99ad4e93a081f380b2d273acd`.
- Selected ID SHA-256: `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- At the hash-verified snapshot, 13,831 of 28,590 selected examples were complete, with 45 duration exclusions (13,876 processed).
- Later read-only metadata samples reached 13,903 completed by 14:57:41 JST. PID 1644 was still present then. The acquisition is therefore not reported as stopped or complete; the later rows are outside the verified snapshot below.

## Stable-prefix integrity result

At 14:53:30 JST the existing `audit_bsd35kcs_prefix_group_coverage.py --verify-media-files` completed on a stable metadata/manifest pair:

- Metadata SHA-256: `feee9b0bffcdfb56beccdada0f7792964cd4cb09d6a07826b0666a3e6ea7ed16`.
- Manifest SHA-256: `20e4053254f17b150be630e14772cb7b09499699553548ab4f3814041c3e30f1`.
- All 13,831 manifest media files existed within the attempt directory and matched both declared byte counts and SHA-256 values.
- Verified media bytes: 18,495,707,674.
- The stable metadata and manifest passed count/hash consistency checks.

The machine receipt is [bsd35kcs-prefix-poststop-audit-20261203.json](../../manifests/pretrained_reuse/bsd35kcs-prefix-poststop-audit-20261203.json). Despite the historic directory name, this is a **live-prefix** audit, not a post-stop or full-run receipt.

## Data-quality findings

The verified prefix contains 23 classes and 1,058 uploaders. Class row counts range from 15 to 2,644 (median 582); uploader support per class ranges from 9 to 224 (median 63). The ten largest uploaders contribute 8,264 / 13,831 rows (59.75%). The metadata declares six duplicate-hash groups, including two cross-class groups and one cross-uploader group; these still require human adjudication.

The latest recorded blinded review status remains 0/453 label judgments from each of two reviewers and 0/8 duplicate judgments from each of two reviewers. Labels are not independently verified. A class with only nine uploader groups cannot meet the roadmap's provisional 200-independent-group screening floor. These counts are a prefix diagnostic, not final source support.

A simple rate from the 13,815 count at 14:47:51 to 13,903 at 14:57:41 is about 8.95 completed records/minute. At that noisy rate, roughly 14,687 remaining selected rows would take about 27 hours. This projection is only an acquisition-planning estimate, not an execution promise.

## Commands and verification

Read-only audit command:

```powershell
python scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07 --verify-media-files --output-json D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-poststop-audit-20261203\prefix-audit.json
```

Focused regression tests: `python -m pytest -q -p no:cacheprovider tests/test_audit_bsd35kcs_prefix_group_coverage.py` — 5 passed.

No GPU/model, DCASE evaluation media/labels, or sealed evaluation was used. No audio was opened for human label scoring in this audit. Do not fit from this prefix. After the existing acquisition is genuinely complete, re-run full-corpus integrity and group/duplicate audits, obtain the two independent blinded reviews, freeze a group-disjoint split, and only then reconsider admission.
