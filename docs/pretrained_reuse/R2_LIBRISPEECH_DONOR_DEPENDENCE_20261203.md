# LibriSpeech distractor donor-dependence audit — 2026-12-03

## Scope

This metadata-only audit read the fixed exact-length train and validation JSONL
files. It joins each question's target sample ID to its three distractor source
IDs, then computes connected components. It opened no audio, features, models,
public test data, or sealed audit. A component is a conservative structural
link induced by candidate reuse; its size is not claimed as an independent
sample count or proof of statistical dependence.

## Results

| Split | Rows | Unique donor IDs | Donor uses | Donors reused | Rows containing a reused donor | Max reuse | Components | Largest component |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 13,902 | 10,913 | 41,706 | 8,133 | 13,896 | 39 | 52 | 580 rows |
| Validation | 3,467 | 2,824 | 10,401 | 2,134 | 3,465 | 28 | 48 | 156 rows |

Two train donor IDs and four validation donor IDs do not appear as target rows
in the task subset. The generator draws from the split-level source pool, which
is broader than the selected question rows; those donor sources remain within
their source split. This audit does not treat that as cross-split leakage.

The result means validation estimates that resample utterances as if all 3,467
were independent would ignore shared candidate-source links. The paired audio
sensitivity report therefore uses 48 donor-connected components for its
bootstrap; its interval remains descriptive because graph connectivity is a
proxy and the split has already been used for checkpoint selection.

## Reproduction

```powershell
python -m scripts.pretrained_reuse.audit_librispeech_donor_dependence `
  --train D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/train.jsonl `
  --validation D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/validation.jsonl `
  --output D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/donor-dependence-audit-v2.json
```

- Train JSONL SHA-256: `e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164`.
- Validation JSONL SHA-256: `275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c`.
- Output SHA-256: `74D5B80CE464555B47DD2FC2B67C9D2C5DBE2517F13FD76E41B2908F00F77EF4`.
- The audit also validates unique target IDs, three distinct donors per row, no self-donor, fixed row counts, and fixed input hashes.
