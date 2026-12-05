# BSD35K-CS review-sample PCM identity audit — 2026-12-05

## Result

The frozen 457-ID manual-review reservation was checked against a stable,
non-live prefix of the licensed BSD35K-CS audio acquisition. The audit verified
the manifest pins and SHA-256/byte length of each WAV, decoded all media to PCM,
and compared a canonical digest over audio shape plus decoded samples.

| Measure | Result |
|---|---:|
| Frozen review IDs | 457 |
| Review WAVs / duration exclusions | 453 / 4 |
| Unique review PCM identities | 453 |
| Stable fit-candidate WAVs | 22,734 |
| Exact reserved-ID overlap | 386 |
| Candidate PCM groups matching review | 386 |
| Additional candidate IDs with matching PCM | 0 |
| Cross-class / cross-uploader PCM matches | 0 / 0 |
| Candidate rows remaining after excluding all reserved IDs and aliases | 22,348 |

All 386 same-ID overlaps had the same decoded PCM. The other 71 reserved IDs
were not present among completed candidate WAVs; the acquisition prefix records
86 duration exclusions overall. We conservatively keep **all 457 reserved IDs**
out of any fit, including IDs not present in this prefix. There were no WAV
container-only variants in the matching groups.

The count of 22,348 is an identity-screened prefix count, **not an admitted
training set**. The prefix has only 22,820/28,590 processed selections, contains
the same taxonomy labels as the source, and does not establish annotation
validity, task usefulness, independent-speaker generalization, or full-corpus
identity closure. Per-class remaining support ranges from 9 (`is-k`) and 16
(`is-w`) to 3,979 (`ss-n`); some narrow classes therefore remain weak even
before label-quality review. We do not drop or relabel these classes based on
their counts.

The public review package still has zero completed human judgments in both
reviewer sheets (including confidence fields). The 453 clips and the four
duration exclusions remain reserved; they were not used for training,
checkpoint selection, or quality claims. No sealed evaluation data or model/GPU
was accessed.

## Reproducibility pins

- Candidate: `bsd35kcs-audio-allowlisted-train-20261203-attempt-08`, stable
  stopped prefix, 22,820 processed / 22,734 completed / 86 excluded.
- Candidate selected-ID SHA-256:
  `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- Candidate media-manifest SHA-256:
  `59260374bc8fa8ae76cbd54a7b4b25af51ebcfcee31025a1025a816f19e9f4e2`.
- Review acquisition manifest SHA-256:
  `170e2bb40d065a49fcb6faf753c299e0a608cd0a34d02f91274204b4aff93ac1`.
- Frozen reservation SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Publisher archive pin: 35,091,942,026 bytes; MD5
  `d47968c99ad4e93a081f380b2d273acd`.
- Restricted run output:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-review-media-identity-20261205-attempt-01`.
- Audit JSON SHA-256:
  `fc31fe9b1d4b34fc611c404fd31ebe973d0fb3870cbf6c6773dfa9ad002629df`;
  restricted matching groups and the expanded fit-exclusion IDs are also kept
  outside Git.
- Script: [`audit_bsd35kcs_review_media_identity.py`](../../scripts/pretrained_reuse/audit_bsd35kcs_review_media_identity.py).

## Disposition

This closes only the waveform-identity question for the pinned 22,734-file
prefix. It does not admit BSD35K-CS for model fitting. Continue the frozen
human-label review and complete source/independent-uploader/group analysis
before any dataset admission or fitting. Keep the separate active acquisition
output untouched; this audit read only the stopped Dec 3 snapshot.
