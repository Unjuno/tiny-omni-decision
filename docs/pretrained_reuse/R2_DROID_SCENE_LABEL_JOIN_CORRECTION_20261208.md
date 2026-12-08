# DROID supplemental scene-label join correction — 2026-12-08

## Correction

A generation-pinned recheck of the same 2,048 success-metadata records found
49 rows with the invalid `scene_id = -1` sentinel. All 2,048 metadata payloads
matched their recorded byte lengths, GCS MD5 values, and SHA-256 hashes. The
earlier raw equality count of 1,827 included those 49 sentinel rows. Excluding
them gives **1,778 joined rows among 1,999 valid-ID rows (88.94%)**. Relative
to all 2,048 sampled records, 86.82% joined; that denominator also includes
the 49 records without a valid scene ID.

This is a corrected metadata-match rate for the existing seed-17 sample, not
coverage over the full DROID corpus, not an independent-scene count, and not a
train/validation split. The 869 unique valid collection IDs still cannot be
treated as 869 independent physical workspaces. The supplemental labels are
coarse GPT-4V-generated room categories; their label quality and value for a
Decision target remain unverified. No fitting is admitted.

The category counts in the initial audit summed labels for all 1,827 raw key
matches, including the invalid sentinel. They are historical diagnostics and
must not be used as valid-ID class counts. The initial audit did not preserve
row-level labels or scene identities, so a corrected class distribution is
not recoverable from its aggregate receipt.

## Reproduction and integrity

- Reproducer: [`recompute_droid_scene_label_coverage.py`](../../scripts/recompute_droid_scene_label_coverage.py).
- Frozen sample rows SHA-256:
  `6ba22d5090b6da1f32b46c888a8d6f9498bdaf5860e07eed799c1c2320079ff6`.
- The script refetched exactly those object names at their recorded GCS
  generations, bounded each metadata body to 256,000 bytes, and verified
  2,048/2,048 byte lengths, MD5, and SHA-256 before reading `scene_id`.
- Aggregate-only receipt, stored outside Git:
  `C:/CodexArtifacts/pretrained-reuse-r2-local/droid-scene-label-audit-20261208-attempt-02/coverage-recheck.json`;
  SHA-256 `6cb8ffb4720b749e372c7db6a68ae40da1349b84fcbdde693c0137600cc428eb`.
- No raw scene IDs, identity values, labels joined to episode paths, media,
  or trajectory payloads were persisted or read. No validation/test/sealed
  audit, model, or GPU was used.
- Focused CPU tests cover sentinel exclusion and inconsistent-count rejection.

## Data gate remains open

This resolves the specific sentinel-count uncertainty only. A physical
workspace identity map, semantic task review, sufficient independent groups,
and a predeclared source-held-out Decision evaluation are still required
before DROID can support a quality-bearing fit. See the original
[source screen](R2_DROID_SOURCE_DATA_SCREEN_20261208.md),
[identity-coverage screen](R2_DROID_RAW_IDENTITY_COVERAGE_20261208.md), and
[initial join audit](R2_DROID_SCENE_LABEL_JOIN_AUDIT_20261208.md).
