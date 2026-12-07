# Native text-cache long-state coverage recheck — 2026-12-08

## Correction

The [2026-12-07 native readiness audit](R2_NATIVE_READINESS_AUDIT_20261207.md)
lists “lossless handling of long text states and language token/query cache”
under `missing_before_fit`. The frozen native-language cache already existed
and had completed successfully before that readiness audit. This recheck
verifies the stored token-window map and feature-array extents against the
implementation and corrects that item as a current blocker.

## Frozen artifacts and method

- Existing cache: `C:\CodexArtifacts\pretrained-reuse-r2\native-language-cache-02`.
- Existing cache run source commit: `6a075d08601fa1076d2ca9ebe51f6da74420de06`.
- Existing cache result: status `PASS_NATIVE_LANGUAGE_CACHE`, 4,382 completed
  states and 22,328 completed question/candidate queries; source receipt says
  zero optimizer updates, no quality evaluation, and no sealed audit.
- The cache was produced with pinned DeBERTa-v3-xsmall and the frozen profile
  in `configs/pretrained_reuse/native_language_cache_v1.json` (SHA-256
  `daacb73079945d62c357f5d006817e15bfcff0c8893f5e32116053ede4d801c5`).
- The cache run's recorded SHA-256 for `native_language.py` is
  `3f5426a35b4b67b13fe3851c758742519b8b5577ba7a286ca20b6976ad009070`.
  The current branch file hashes to
  `f0b659ad53ebd27e1edfcb1a4c9b3531cca7225b5551966da4ee83616da5d4e7`;
  their decoded source lines are identical (byte hashes differ because line
  endings differ). The run receipt also pins `capture_native_language.py`
  (`9fc16c2b1c110160f4c39af26795596063ef3d966982fc3867f2cc061e11cc5f`) and
  `native_language_cache.py`
  (`ef2fece1c9b2b268a79e700390832e55741017766f35f49eed4a38d48358729c`).
- The implementation uses 510 content tokens per window plus CLS/SEP, with a
  32-token overlap. It encodes the complete state with truncation disabled,
  removes duplicated overlap outputs, restores one CLS and one SEP, and fails
  if the reconstructed token count differs. This preserves token coverage;
  it does **not** provide global self-attention across a state longer than one
  window.
- This recheck read only saved index/segment metadata and cached feature-array
  extents. It did not load or run a model, read labels or predictions, select a
  checkpoint, or use GPU. The validation portion was checked only for the same
  preprocessing integrity as train.

## Reproduced findings

The 4,382 indexed states have exactly matching expected and persisted spans.
All features cover their complete token sequence, including the single CLS
and SEP output rows, with overlap tokens retained once.

| Split | States | >512 total tokens | Windows | Stored token rows |
|---|---:|---:|---:|---:|
| Train | 2,626 | 28 | 2,654 | 375,078 |
| Validation | 1,756 | 10 | 1,766 | 237,067 |
| Total | 4,382 | 38 | 4,420 | 612,145 |

The longest state is 824 total tokens including special tokens. Both saved
float32 feature banks have the expected row count and width 384. The cached
features for all 38 long states are finite. Existing unit tests for this
windowing and cache plan pass: `python -m pytest tests/test_native_language.py
tests/test_native_language_cache.py -q` → **31 passed**.

The 38 long states fit into two windows under the fixed profile. Full token
coverage rules out silent tail truncation, but windowing limits context across
the 510-token boundary. We did not use task labels or predictions to estimate
whether those long-state examples are harder, and make no quality claim from
this integrity check.

## Artifact pins

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `result.json` | 162,212 | `21d427849547541ff3824843b3c2e5e855a6a958fbc88e21ae9e037ffe405278` |
| `index.json` | 56,302,070 | `3ab72e851ac1534f0c543bd4d1b7b928cb2d98541343d0cae4ae1231a782ac49` |
| `segments.json` | 544,030 | `6f2fef4923a4844c260656c1ddf3f3a3158ff9fb2508f1939d5738d8ba91be28` |
| `train-states.npy` | 576,119,936 | `88a010df86f21ffaa94a40f6e6dedab75e73be0bebe54e17dfa01fb5138f6e99` |
| `validation-states.npy` | 364,135,040 | `e641908412b8c7fbab0ba122767cd2c7f396e0e56cbc05842d0f0b1c2a412a11` |

The complete machine-readable recheck is
[`native-long-text-cache-recheck-20261208.json`](../../manifests/pretrained_reuse/native-long-text-cache-recheck-20261208.json).
