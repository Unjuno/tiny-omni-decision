# BSD35K-CS blind-review WAV metadata gate — 2026-12-05

## Result

The original frozen review package is **not safe to distribute for blind human
review**. A read-only RIFF chunk audit of all 453 reviewable WAVs found
`fmt `, `LIST`, and `data` in every file. `LIST` is a metadata-bearing chunk
and may expose source-side metadata. This audit inspected only chunk identifiers
and lengths; it did not read chunk payload values or open the restricted label
key.

The sanitized attempt-02 package has only `fmt ` and `data` chunks in all 453
files. Its manifest declares that all other chunks were removed. However, the
existing scorer is hash-pinned to attempt-01's package and exact audio bytes.
It therefore cannot yet verify responses collected against attempt-02. Neither
package has been sent to reviewers, and no reviewer sheet has been changed.

| Package | WAVs checked | RIFF layout | Package manifest SHA-256 | Disposition |
|---|---:|---|---|---|
| attempt-01 | 453 | `fmt `, `LIST`, `data` (all 453) | `5ac0dc61a430f750402eeefd2ac034d411f064cc514f1130d2f53a07b4295bb41` | Do not distribute |
| attempt-02 | 453 | `fmt `, `data` (all 453) | `d9f83e9d463641f8627863c172fab9fc3c950e4088bc791528c11622b92e36fd` | Sanitized, scorer compatibility unresolved |

Both packages preserve the same frozen sample-ID order hash
`068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e` and
the same reviewer-order hashes. Their audio-set hashes differ because attempt-02
strips RIFF metadata.

## Safeguard added

The local HTML renderer now fails closed unless every WAV contains exactly one
`fmt ` and one `data` chunk and no other RIFF chunk. A regression test verifies
rejection of a `LIST` metadata chunk. The renderer was not run against attempt-02
because rendering alone would create review pages whose results the current
scorer cannot accept. An earlier local attempt-01 render exists outside the
repository; it must not be distributed or used. No package, response sheet,
restricted key, model, or GPU artifact was modified.

## Required next work

Before any reviewer sees audio, prepare a scorer path that binds the sanitized
attempt-02 manifest and audio set to the correct frozen restricted key, while
keeping the key unopened until both independent review sheets are complete.
Then validate the full package, create reviewer pages from attempt-02 in a new
output directory, and issue a new package/scorer receipt. Do not silently relax
the existing hash checks or substitute original WAV hashes for sanitized WAVs.

The blind review remains pending; BSD35K-CS remains **not admitted for fitting**.
