# BSD35k-CS duplicate-review scoring gate — 2026-12-03

## Superseding metadata-blinding notice — 2026-12-03

The original attempt-01 WAVs were later found to contain descriptive RIFF
metadata. Preserve that package, but do not send it to reviewers. The scorer is
now pinned to the sanitized attempt-02 manifest SHA-256
`6fdbd39ced21c575bc4034278f04e702b869f51848f244592d72e50a5bf6b573`; it
requires the declared policy that only `fmt `/`data` chunks remain. The new
restricted key hash is
`e6ee9430bdcd5818d932e87289560f0e241a8d4e1b4a9446995acb2a34a13798`. All
eight audio hashes and four duplicate groups remain consistent, and both new
reviewer sheets are blank. See [metadata leak and sanitization
report](R2_BSD35KCS_REVIEW_METADATA_LEAK_AND_SANITIZATION_20261203.md).

## Purpose

The separate eight-row exact-duplicate review package cannot use the existing
457-row frozen-sample scorer. This CPU-only scorer is dedicated to that
addendum. It preserves the existing package, reviewer sheets, restricted key,
and acquisition. It does not create a fit dataset or admit the corpus.

Before scoring, it verifies package/key status and source-manifest binding,
checks all eight reviewer audio files against the restricted file hashes and
the public package's audio-set hash, and verifies each reviewer's independently
frozen row-order hash. It then requires every judgment, confidence value, and
ambiguity explanation to be present and valid. It reports item-level
inter-rater agreement and, per duplicate-media group, whether each reviewer is
consistent across identical audio, whether reviewers agree, whether source
labels conflict, publisher-label agreement (which is not ground truth), and
whether the group needs adjudication. Output status always remains
`REVIEWS_SCORED_CORPUS_NOT_ADMITTED`.

The scorer is pinned to the real package manifest SHA-256
`0fdfe1f89d54f7ce337b9bc97abe9671e8a418e116e7bd173b6e37d7e0252902` and the
rendered `taxonomy.txt` SHA-256
`ffeb4ae7dd379903d9dda86212cc73583638e57f5843c4794d024d9dc1b5a80b`. The
package manifest's `pinned_taxonomy_member_sha256` identifies the upstream
taxonomy member; it is not the hash of the human-readable rendered file, so the
scorer pins both artifacts separately.

## Verification

- Three synthetic CPU tests cover completed scoring, incomplete-sheet rejection,
  and modified-audio rejection.
- The scoring code was also run read-only against the real eight-row package.
  All package, key, audio-hash, and blinded-order checks passed; scoring then
  failed closed at the first empty judgment in the untouched reviewer sheet, as
  required. No review result was generated.
- Combined focused suites: 16 passed. Ruff and `git diff --check` passed.
- No reviewer judgment, model, GPU, sealed evaluation, or fit data was used.

The script can be run after both independent sheets are complete, with a new
output path kept beside the restricted key:

```powershell
python scripts/pretrained_reuse/score_bsd35kcs_duplicate_review.py `
  <review-package> <restricted-key> <reviewer-1.csv> <reviewer-2.csv> `
  --output <new-restricted-output.json>
```

Do not distribute the restricted output with reviewer-facing files. Even a
completed score only informs label adjudication; independent label review,
rights, complete-corpus identity closure, and task-validity gates remain before
any fitting.
