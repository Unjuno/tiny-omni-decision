# BSD35K-CS full-candidate group-support ceiling — 2026-12-05

## Decision

Reconstructing the complete pinned metadata-only training candidate shows that
**download completion cannot clear the project's provisional per-class group
support screen**. After excluding all 457 reserved human-review IDs, 17 of 23
classes have fewer than 200 uploader proxies and five have fewer than 30. This
is a support ceiling for the candidate metadata, not a model-accuracy ceiling.
An uploader is not a verified independent person, session, device, or
recording environment; the proxy may overstate true independent support.

BSD35K-CS remains `NOT_ADMITTED_FOR_FIT`. The independent label-review sheets
remain blank, the full media acquisition and identity closure are incomplete,
and actual recording-group identities are not established. Do not start a
multi-output fit or drop sparse classes to pass the screen.

## Reconstructed candidate support

The two pinned metadata archives were read through the repository's
`candidate_train_rows(seed=17)` logic. The complete allowlisted selection has
28,590 records, matching the running attempt's frozen selected-ID count and
selected-ID-set hash. All 457 frozen review IDs are unique and are members of
that candidate; they were excluded before reporting fit-candidate support.
No blind ID values are included here.

| Class | Rows after review-ID exclusion | Uploader proxies |
|---|---:|---:|
| fx-a | 656 | 162 |
| fx-el | 1,933 | 238 |
| fx-ex | 781 | 104 |
| fx-h | 1,327 | 367 |
| fx-m | 1,472 | 236 |
| fx-n | 581 | 171 |
| fx-o | 4,333 | 558 |
| fx-v | 1,651 | 161 |
| is-e | 1,294 | 72 |
| is-k | 18 | 5 |
| is-p | 1,691 | 79 |
| is-s | 269 | 24 |
| is-w | 16 | 3 |
| m-m | 1,802 | 187 |
| m-si | 1,277 | 165 |
| m-sp | 909 | 68 |
| sp-c | 21 | 12 |
| sp-p | 37 | 11 |
| sp-s | 940 | 95 |
| ss-i | 327 | 156 |
| ss-n | 4,282 | 421 |
| ss-s | 539 | 86 |
| ss-u | 1,977 | 343 |

After reservation, the candidate contains 28,133 rows and 2,096 distinct
uploader proxies. The ten largest account for 12,914 rows (45.90%); the largest
accounts for 2,995 rows. Seventeen classes have fewer than 200 uploader
proxies, five have fewer than 30, and `is-w` has only 16 rows across three
uploaders. The provisional 200-group rule is a screening threshold, not proof
of quality; nonetheless, the full metadata ceiling is already below it for
most classes.

The count is an upper bound: duration exclusions, missing or corrupt media,
duplicate-media unions, and genuine shared-source identity can only reduce
the usable independent support. Finishing the archive cannot create new
uploader groups or fill absent classes. The live acquisition remains
untouched; this report does not recommend stopping it.

## Reproduction pins and limits

- Repository source commit: `19a1f6f7d74b6ceb47212ab670425d134fe93c64`.
- BSD35k-CS metadata archive SHA-256:
  `b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51`.
- BSD35k-CS CSV member SHA-256:
  `2128c89e39d2024ac015bb7053e07099ec287d89122ea0c084e8a3460ab6d363`.
- BSD10k metadata archive SHA-256:
  `c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1`.
- Selected candidate ID-set SHA-256:
  `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- Reserved review-ID file SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Local metadata output: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-full-metadata-group-support-ceiling-20261205-attempt-01\summary.json`.
- Aggregate output SHA-256:
  `47c4d22187b2158707fe5942ce50aa0a71f84b6f2bfbf0ee6d4019d6a110074f`.

This audit read pinned metadata and aggregate class/uploader fields only. No
audio, reviewer judgments, source media labels beyond the class metadata,
model/features, test partition, or sealed audit was opened. It did not hash
media files, validate final train/validation folds, estimate model performance,
or establish that different uploaders are independent.

## Next data action

Do not perform further acquisition-prefix recounts. Preserve the active
download and complete the already-prepared independent blind label review.
After the acquisition reaches a terminal state, do one final full-corpus media
and identity validation. If the review or independent source support still
fails, reject BSD35K-CS for fitting and prioritize a different source with
verified per-class independent groups and task-valid labels.
