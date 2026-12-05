# BSD35k-CS group-split determinism and partial media-identity audit — 2026-12-03

## Finding

The uploader-presence fold builder iterated over Python `set` values while
summing floating-point class weights. With the same pinned 28,590-row
candidate and seed 17, the pre-fix implementation produced different
assignment hashes under `PYTHONHASHSEED=1`, `17`, and `999`:

| Hash seed | Assignment SHA-256 |
| --- | --- |
| 1 | `2c7ecddba7a70360b293fe75aec80ba9f52db1dbd0b9c34842c0fa1f51809e24` |
| 17 | `d169ff53e51c9104bab4caf2d21320fc2d00df26dfbe1d46f7feb96a8af882db` |
| 999 | `927f9a4ab2f1d6c8c5caf028832f2d92827f97fb7436c7ea2515070df0773c7a` |

The third value above must be read exactly as recorded by the command receipt;
the original metadata preflight's assignment hash
`04c24eb7cb0dcd2c65d9928adb98cb96bd7d45225bca72a8098bc30e240ee8dd` was not
reproduced from the pinned inputs. Its origin remains `UNKNOWN`. That earlier
artifact was a metadata-only split diagnostic, not a fit or model evaluation.

Both sums now iterate over sorted class labels. The fixed implementation
produced the same assignment SHA-256
`d169ff53e51c9104bab4caf2d21320fc2d00df26dfbe1d46f7feb96a8af882db` under
`PYTHONHASHSEED=1`, `17`, `999`, and the default randomized seed for all 2,218
uploader groups. A regression test starts three isolated Python processes with
different hash seeds. The metadata-only 5-fold assignment remains a diagnostic;
it is not an approved final train/validation split.

## Live acquisition prefix

At the captured manifest snapshot, attempt-07 was still `IN_PROGRESS`: 4,508
items had been processed, consisting of 4,496 acquired WAVs and 12 explicit
over-duration exclusions. The manifest snapshot SHA-256 is
`1a52399c576525b70d7cbf5cea8a0b9d87ccc3e66c4ffc07849f4b32b1262e7e`. Across
those 4,496 records, the manifest reports four exact duplicate-hash groups
(four excess rows). Two groups have different source classes; one of those
also crosses uploader folds under the corrected deterministic assignment.
The prefix cannot characterize the complete corpus because acquisition order
is not a representative sample.

No audio waveform, model, GPU, public evaluation label, or sealed-audit data
was opened. No records were removed, relabeled, or used for fitting. The
machine-readable receipt is
[`bsd35kcs-group-split-determinism-20261203.json`](../../manifests/pretrained_reuse/bsd35kcs-group-split-determinism-20261203.json);
the full local prefix details are retained outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-uploader-fold-determinism-20261203-attempt-01\prefix-audit.json`
(SHA-256 `914dd1b7e05377a85192afe19467e6ad50706945b5bfc9a618cbc27f9cb19adb`).

## Decision and remaining data gates

`BSD35k-CS` remains `NOT_ADMITTED_FOR_FIT`. The completed-corpus validator
already fails closed when exact media hashes cross uploader folds. Do not
delete duplicate examples to make that check pass: retain the source records,
group exact media identities together for split construction, and resolve
cross-class duplicate labels in the blinded review or adjudication process.
The existing 453-row review package remains unreviewed. After full acquisition,
re-run media hash closure and per-class/uploader support on the frozen corpus;
then complete independent audio-only label review before considering an
audio-specific frozen-feature Path A. This audio source cannot establish
multimodal benefit by itself.

The frozen 453-row label sample contains none of the duplicate records in the
captured prefix. A separate eight-row blind addendum now covers the four known
duplicate groups without changing or replacing the frozen sample; see the
[duplicate-review addendum](R2_BSD35KCS_DUPLICATE_REVIEW_ADDENDUM_20261203.md).

## Code and verification

- Parent commit: `e1ccacb480cbbe532e9055c205ff8a0c116a1f3f`.
- Fixed source SHA-256: `FE85761BEDC6BA2289109310EDDC9C5D8AD6C5CA3A4039D905E925DE48A8879B`.
- Regression test: `tests/test_audit_bsd35kcs_metadata.py::test_uploader_presence_folds_are_stable_across_python_hash_seeds`.
- Targeted CPU tests: 11 passed across the metadata audit and completed-corpus validator.
- Ruff on changed code and tests: passed.
- No GPU, paid compute, or acquisition-process intervention.
