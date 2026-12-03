# BSD35k-CS frozen blind label-review scorer gate — 2026-12-03

## Superseding metadata-blinding notice — 2026-12-03

A later RIFF audit found descriptive metadata in all 453 WAVs in the original
attempt-01 package. That package is preserved but must not be used for review.
The scorer now accepts only the metadata-stripped attempt-02 package, whose
manifest SHA-256 is
`d9f83e9d463641f8627863c172fab9fc3c950e4088bc791528c11622b92e36fd` and
restricted-key SHA-256 is
`29b83e30d286ad4962cf759470f1e55e10c51ce07b6c6c66d10dc6eab78d4036`. The
attempt-02 audio was verified to contain exactly RIFF `fmt `/`data` chunks.
Reviewer sheets are still blank. See [metadata leak and sanitization
report](R2_BSD35KCS_REVIEW_METADATA_LEAK_AND_SANITIZATION_20261203.md) for the
receipt and exact local output paths.

## Scope and result

The frozen 457-ID, 23-class sample has a read-only CPU scorer for completed
independent audio-only review sheets. This closes an input-integrity gap in the
scorer implementation; it does not mean the human review has happened. Both
reviewer sheets remain untouched and blank, so no agreement or label-quality
result exists. The review sample remains reserved from fitting and the source
corpus remains `NOT_ADMITTED_FOR_FIT`.

## Fail-closed input binding

Before reading judgments, the scorer pins the restricted-key, package-manifest,
and reviewer-instruction SHA-256 values for this frozen package. It checks the
manifest's blinded/unreviewed status, source-manifest digest, sample order,
sample/reviewable/excluded counts, and verifies all 453 reviewable audio files
against their restricted-key hashes and the aggregate hash set. It rejects
extra/missing package audio. Each response row must name the matching
`audio/<blind_id>.wav`, and each reviewer's row order must match that reviewer's
frozen order hash. The final report includes hashes for both response sheets.

The pinned values are:

- Restricted key: `3f7f33283856b44a39dd4783b1d69308efd0c886783424a65e65f275ade5f701`
- Package manifest: `5ac0dc61a430f750402eefd2ac034d411f064cc514f1130d2f53a07b4295bb41`
- Instructions: `a6a3269af695175b0f3701823e8827940331992682a117054a65c22a6b9a17e8`
- Source media manifest: `170e2bb40d065a49fcb6faf753c299e0a608cd0a34d02f91274204b4aff93ac1`
- Sample ID order: `068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e`
- Reviewable audio hash set: `a9610c285a23b338a2c200d4310fa012546741870c8f25c59f33a576d64a5350`

## Verification

- Real frozen package: all 453 audio files, package bindings, 4 duration
  exclusions, 23 source classes, and both reviewer order hashes verified.
- Synthetic CPU tests: 7 passed, including modified-audio and reordered-row
  rejection. Ruff passed.
- No labels were read from the restricted key for scoring, no reviewer sheets
  were modified, no model/GPU was used, and sealed evaluation was not accessed.
- The live allowlisted acquisition remains in progress. At the latest metadata
  snapshot it had processed 5,388 records (5,376 completed, 12 explicit
  duration exclusions) out of 28,590 selected; PID 1644 remained active. This
  is not full-corpus identity closure or admission evidence.

The scorer must only be run after both independent sheets are complete, with
the original frozen package and a new restricted output path. Any scored label
audit is descriptive agreement with publisher labels, not model accuracy or
proof of ground truth. Adjudication, full media-identity closure, source/task
validity, and the remaining R1/R2 gates are still required before fitting.
