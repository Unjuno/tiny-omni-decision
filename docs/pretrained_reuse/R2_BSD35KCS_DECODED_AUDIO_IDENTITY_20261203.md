# BSD35k-CS exact decoded-audio identity audit — 2026-12-03

## Scope

Added a read-only decoded-PCM identity check for the previously verified
15,303-row prefix. The live manifest was longer at audit time; rows after the
fixed prefix were excluded. The prefix SHA-256 was verified before media
inspection, and every encoded WAV SHA-256 was rechecked against its manifest.
All PCM samples were read exactly. No resampling, downmixing, normalization,
or floating-point conversion was applied. Identity includes channel count,
sample width, sample rate, frame count, and exact PCM bytes.

## Results

| Identity method | Unique identities | Duplicate groups | Excess rows | Cross-class groups | Cross-uploader groups |
|---|---:|---:|---:|---:|---:|
| Encoded WAV SHA-256 | 15,297 | 6 | 6 | 2 | 1 |
| Decoded PCM identity | 15,296 | 7 | 7 | 2 | 1 |

One decoded duplicate group has container variation: different encoded-file
hashes resolve to the same exact PCM identity. The added group does not raise
the cross-class or cross-uploader duplicate counts. In this prefix, that extra
exact-content group is contained within a single class/uploader group; the
existing uploader-grouped split therefore still keeps it together. The result
shows that encoded-WAV hashes alone undercount exact decoded duplicates, but
does not establish the full-corpus count.

## Quality and safety boundary

The receipt is bound to the fixed 15,303-row manifest prefix
`936c4d8e13da5d0c288a355904187a1f39b0738dbbf3195da486b5d683bd6d7a`. All
15,303 encoded media hashes matched and all WAV payloads decoded to the
declared sample count. The audit reports aggregate counts only; it does not
write individual sound IDs, uploader IDs, classes, or waveforms.

This is not a label-quality audit and does not admit the source for fitting.
The 453-item independent label review and 8-row duplicate adjudication remain
blank. The complete-corpus validator now joins source groups by uploader,
encoded WAV identity, and decoded PCM identity, and checks that duplicate
decoded audio cannot cross folds. The running acquisition is incomplete, so
that validator has not certified the full corpus; later rows were not covered
by this audit. No GPU, model, sealed evaluation, or fitting was used.

The canary and invariance tests are in
[`test_audit_bsd35kcs_decoded_audio_identity.py`](../../tests/test_audit_bsd35kcs_decoded_audio_identity.py).
The fixed-prefix scan was repeated after changing the implementation to stream
PCM samples; attempt-01 and attempt-02 aggregate metrics match exactly. The
final implementation passed 21 focused CPU tests across the identity audit,
split grouping, and corpus validator, plus Ruff. The report writer refuses to
overwrite an existing audit artifact. With C: at zero free bytes, pytest temp
files were placed on D:; no existing files were removed.

External audit JSON:
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-decoded-identity-20261203-attempt-02\audit.json`
SHA-256: `F448B59CC3F1C10C0F5F961B91202F345DCA8B196E4C331300B4416901253D53`.
The earlier attempt-01 output remains preserved.
Machine receipt: [`bsd35kcs-decoded-audio-identity-audit-20261203.json`](../../manifests/pretrained_reuse/bsd35kcs-decoded-audio-identity-audit-20261203.json).
