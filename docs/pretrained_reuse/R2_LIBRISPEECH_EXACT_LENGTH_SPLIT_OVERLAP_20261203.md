# LibriSpeech exact-length split-overlap audit — 2026-12-03

## Result

The frozen `exact_wordcount_hard` train and development-validation JSONL were
rechecked for exact identity and normalized transcript leakage. The audit
failed closed unless both input SHA-256 values matched the fixed artifacts.
All tested cross-split overlaps were zero:

| Check | Overlap |
|---|---:|
| Sample ID | 0 |
| Audio asset ID | 0 |
| Speaker ID | 0 |
| Chapter ID | 0 |
| Normalized target transcript | 0 |
| Normalized text from any option | 0 |
| Train targets appearing in validation options | 0 |
| Validation targets appearing in train options | 0 |
| Exact-hard distractor source IDs reused across splits | 0 |

Normalization is NFKC, Unicode casefolding, punctuation-to-space, and
whitespace collapse. Inputs were 13,902 train rows (SHA-256
`e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164`) and
3,467 validation rows (SHA-256
`275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c`).

## Remaining data limitation

Distractor donors are reused **within** each split: 8,133 train donor IDs are
used more than once (maximum 39 uses), and 2,134 validation donor IDs are
reused (maximum 28). The separate donor-component audit reports 52 train and
48 validation connected components; it treats shared donor connectivity as a
dependence warning, not proof of statistical dependence. Any uncertainty
estimate for this exposed validation should resample donor-connected
components rather than treating every row as independent. This audit did not
test acoustic or semantic near-duplicates; exact normalized text checks do
not establish that no similar sentences occur across splits.

These results establish metadata-level separation for this particular frozen
development pair only. The validation set already influenced development and
checkpoint selection; this is not a blind evaluation and does not provide an
independent quality claim. No audio, model, feature cache, public test, or
sealed audit was opened. No data or checkpoint was changed.

## Reproduction

Run `scripts/pretrained_reuse/audit_librispeech_exact_length_split_overlap.py`
with the frozen `train.jsonl` and `validation.jsonl` and a new output path.
It verifies the exact input hashes, reports only aggregate overlap counts,
and refuses changed inputs. The machine receipt and report remain outside Git
at `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\librispeech-exact-length-split-overlap-20261203-attempt-01\\report.json`
(SHA-256 `4083d78c557013f35fe65f5b868deeca26b20617fc12c3fd8d6430206991b919`).

The pinned audit script SHA-256 is
`dcc29942812ac085e3eb3ebad45046cc4d3a9a7490988be981797b4ef63bed7b`.

