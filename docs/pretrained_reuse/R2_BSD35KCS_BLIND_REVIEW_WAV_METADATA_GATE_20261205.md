# BSD35K-CS blind-review WAV metadata gate — 2026-12-05

## Result

The original frozen review package is **not safe to distribute for blind human
review**. A read-only RIFF chunk audit of all 453 reviewable WAVs found
`fmt `, `LIST`, and `data` in every file. `LIST` is a metadata-bearing chunk
and may expose source-side metadata. This audit inspected only chunk identifiers
and lengths; it did not read chunk payload values or open the restricted label
key.

The sanitized attempt-02 package has only `fmt ` and `data` chunks in all 453
files. Its manifest declares that all other chunks were removed. The renderer
now accepts only the two explicitly pinned package manifests and applies a
strict RIFF chunk allowlist. The scorer accepts sanitized attempt-02 only when
the caller also supplies the exact attempt-01 reference package. After review,
it verifies the restricted key hash, every reference WAV hash against that key,
and exact decoded PCM identity between each sanitized clip and the matching
reference clip. It also checks the sanitized package hash set and manifest.

The sanitized attempt-02 review pages have now been generated in a new output
directory. They are not yet reviewed and the corpus remains unadmitted.

Before reading the restricted key, the scorer verifies both public response
CSVs against their pinned reviewer-specific orders and checks that all judgment
and confidence fields are complete. This was exercised against the real blank
attempt-02 sheets with a nonexistent key path: it stopped at the incomplete
sheet check and did not access that path.

| Package | WAVs checked | RIFF layout | Package manifest SHA-256 | Disposition |
|---|---:|---|---|---|
| attempt-01 | 453 | `fmt `, `LIST`, `data` (all 453) | `5ac0dc61a430f750402eeefd2ac034d411f064cc514f1130d2f53a07b4295bb41` | Do not distribute |
| attempt-02 | 453 | `fmt `, `data` (all 453) | `d9f83e9d463641f8627863c172fab9fc3c950e4088bc791528c11622b92e36fd` | Sanitized, review-ready; scorer requires original reference |

Both packages preserve the same frozen sample-ID order hash
`068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e` and
the same reviewer-order hashes. Their audio-set hashes differ because attempt-02
strips RIFF metadata.

## Safeguard added

The local HTML renderer now fails closed unless every WAV contains exactly one
`fmt ` and one `data` chunk and no other RIFF chunk. It accepts attempt-02 only
by exact pinned package hash and declared metadata policy. Regression tests
reject a `LIST` chunk. The scorer is tested for missing-reference rejection,
changed-PCM rejection, and refusal before key access on incomplete sheets. No
restricted key was opened in preparing or rendering the pages. No package,
response sheet, model, or GPU artifact was modified.

The safe reviewer pages are at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-blind-review-ui-20261205-attempt-02\reviewer-1.html`
and `reviewer-2.html`. Render receipt SHA-256:
`ba259e76f6c01c81fda10db72eebb864d65032640d92e1f8dbd706f0c0137b84`.

## Required next work

Two independent reviewers must complete the safe pages and return their CSVs.
Only then run the scorer with the restricted attempt-01 key, the attempt-02
review package, and attempt-01 as `--reference-review-package`. Preserve both
reviewer orders and all current hash checks; do not substitute raw WAV hashes
for sanitized WAV hashes.

The blind review remains pending; BSD35K-CS remains **not admitted for fitting**.
