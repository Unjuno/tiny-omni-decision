# BSD35k-CS independent label-review status — 2026-12-03

At 2026-12-03 04:26:44 JST, the two existing reviewer packages were checked
read-only. The check counted CSV rows and nonblank response fields, and hashed
the sheets and package manifests. It did not open audio, inspect source labels,
or write blind IDs or filenames into the receipt.

| Review package | Reviewer sheets | Rows per sheet | Judgments per sheet | Confidence entries per sheet |
| --- | ---: | ---: | ---: | ---: |
| Main blind label review | 2 | 453 | 0 | 0 |
| Duplicate-label adjudication | 2 | 8 | 0 | 0 |

All four sheets are still blank. No inter-rater agreement, publisher-label
agreement, or human-confirmed label quality can be reported. This is not a
negative quality result; the review has not happened. BSD35k-CS remains **not
admitted for fitting** until the independent review and duplicate adjudication
are completed.

The check keeps blind IDs and audio paths out of the versioned receipt. It
records only row counts, blank-field counts, and file hashes so a later review
can be distinguished from this snapshot. See the machine-readable
[`bsd35kcs-label-review-status-20261203.json`](../../manifests/pretrained_reuse/bsd35kcs-label-review-status-20261203.json).
