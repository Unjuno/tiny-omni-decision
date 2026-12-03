# BSD35k-CS live-prefix coverage recheck — 2026-12-04

## Result

A stable, metadata-only snapshot was captured from the still-running allowlisted training-source acquisition. The audit used `scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py` at source commit `2def3ff0d1b2fe4cc0b6601fd9072625a35ad680` and wrote the machine-readable receipt at `manifests/pretrained_reuse/bsd35kcs-live-prefix-group-coverage-20261204.json`.

At the snapshot time, **19,691 of 28,590 selected rows had completed**, with 65 duration exclusions (19,756 processed) and 8,834 still unprocessed. The prefix covered all 23 classes and 1,516 uploader groups. Top-ten uploader concentration was 54.15%; per-class unique-uploader support ranged from 13 to 363 (median 97). The manifest declared 12 exact-hash duplicate groups (12 excess rows), including two cross-class groups and one cross-uploader group.

The audit's exact snapshot time, run-metadata hash, and media-manifest hash are recorded in the receipt. It validated a self-consistent metadata snapshot, but **did not rehash the 19,691 media files**. Duplicate counts are therefore manifest-declared, not independently verified media identity at this expanded prefix. The acquisition was not complete, and the sequential prefix may be selection-order biased; these counts do not establish completed-corpus coverage or label quality.

## Review and admission

A separate read-only check found both main blind-review sheets blank (0/453 judgments each) and both duplicate-adjudication sheets blank (0/8 each). Their SHA-256 hashes were recorded during the check:

| Package | Sheet | Rows | Judgments | SHA-256 |
|---|---|---:|---:|---|
| Main label review | reviewer-1.csv | 453 | 0 | `B3B0BD463F64999D57F0ABF9BADE74FF054F22D42FA4D43A98882CF9055B0A43` |
| Main label review | reviewer-2.csv | 453 | 0 | `CC5E8881AD1B6935304495A985DA246293E36A3E596BF1880CB0A47CF188E393` |
| Duplicate adjudication | reviewer-1.csv | 8 | 0 | `17A393A9A3D5A9B94E2471FC50DED93F4B3F950D6F9D9CC77ED1E8EE94FF7B7B` |
| Duplicate adjudication | reviewer-2.csv | 8 | 0 | `10E6468C9B3A4B81CA18E293BC76F43CF6B47EA33AB3089E187882D2BC47E782` |

No audio payload, source label, model, GPU, or sealed evaluation data was opened by this recheck. It does not admit BSD35k-CS for fitting. Admission still requires completed acquisition, full media/hash and split validation, human label review and duplicate adjudication, and a task-appropriate independent evaluation design.

## Interpretation

The prefix provides more uploader diversity than the earlier 6,197-row snapshot, but the 1,516 uploader count is not equivalent to independent recording sessions or speakers. The duplicate groups and low-support classes remain relevant data-quality risks. The next evidence should come from the completed corpus integrity audit and the outstanding blind review; further model fitting on this partial, unreviewed corpus would be premature.
