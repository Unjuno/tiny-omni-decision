# CATER preserved-artifact reconciliation — 2026-12-02

## Why this addendum exists

The metadata-only CATER source preflight dated 2026-12-01 correctly recorded
that its own process did not acquire or open data, but it did not reconcile
older CATER media, frozen features, checkpoints, and a saved evaluation already
present under `D:\CodexArtifacts\pretrained-reuse-r2`. This addendum records
that current local evidence. It does not replace the source preflight or
authorize another CATER fit.

## Preserved data integrity

The preserved selected-video cohort is at
`D:\CodexArtifacts\pretrained-reuse-r2\cater-temporal-media-20261113-attempt-02`.
The archive receipt records the CATER Box static URL, 14,215,629,625-byte
archive, range-based member extraction (the complete archive was not
downloaded), 1,504 fetched videos, and 4,676,061,576 extracted media bytes.
The archive itself has no full-file hash or stable ETag in the receipt.

This reconciliation recomputed SHA-256 and byte length for every media file
against the retained `media-manifest.jsonl`:

| Check | Result |
|---|---:|
| Manifest rows / verified files | 1,504 / 1,504 |
| Total media bytes | 4,676,061,576 |
| Train / validation video groups | 1,196 / 308 |
| Train-validation video-ID overlap | 0 |
| Exact media hashes shared across splits | 0 |
| Missing, size-mismatched, or hash-mismatched files | 0 / 0 / 0 |
| Media-manifest SHA-256 | `13cdb158d79fafb62f1e71713d1f24c7a76b5515b47f3a3ce0e6d626fd897673` |

The source task feasibility receipt gives the exact train/validation manifest
hashes as `23ccef3c1eebf90bafb6726d1933c8105b0acf96f6c02d581d50bc95c56de2e8`
and `dd9e7920026228d1e8442aea45883c36f1def7f54e96dd126856165b20079fa0`.
These establish local byte and group integrity, not label correctness, visual
near-duplicate absence, or rights to every embedded asset.

## Existing Path A result (read-only; not rerun)

The retained evaluation is
`D:\CodexArtifacts\pretrained-reuse-r2\cater-temporal-readout-20261114-attempt-02`.
Its report identifies a four-interval, option-conditioned temporal Decision
readout using frozen VideoPrism features and a MiniLM text/option path. It
records 1196 train and 308 validation video groups, 4,360 train queries, and
1,120 validation queries. The reported resident parameter accounting is
114,365,184 VideoPrism + 17,389,824 MiniLM + 510,721 readout = **132,265,729**
unquantized parameters.

The report states `checkpoint_reuse_only=true`: this report did not train the
readout. It reused checkpoint files whose recorded source directory,
`cater-temporal-readout-20261114-attempt-01`, is now absent. The selected
checkpoint files are present in attempt-02 and match their reported hashes,
but the training history and selected epoch are null, and the original source
code working tree was marked dirty. The report includes readout/head source
hashes, but their source files are not present in the current tracked worktree.
Therefore this is preserved evaluation evidence, not a fully reproducible
training lineage.

| Saved development result | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|
| Video condition (sample-weighted) | 0.18839 | 1.88162 | 0.83704 | 0.01705 |
| Text-only condition (sample-weighted) | 0.19464 | 1.88106 | 0.83694 | 0.01392 |

Important baseline correction: this is **not a four-choice task**. The
validation option-count distribution is 5:221, 6:238, 7:190, 8:189, 9:144,
10:138. The per-question uniform-random expectation is therefore
`sum(count_k / k) / 1120 = 0.14682` (14.68%), not 25%. The observed video
Accuracy is above that simple baseline, but below the text-only point estimate.
The paired scene bootstrap for video-minus-text macro interval Accuracy is
`-0.00640` with a 95% percentile interval `[-0.02075, 0.00775]` over 308
scenes (2,000 replicates, seed 1701); it does not establish a video advantage.

The report's static-first, interior-shuffle, reverse-interval, and
permuted-video aggregate metrics are nearly unchanged from the original video
condition. This does not demonstrate that the readout used temporal video
evidence. The validation was used by a fixed development selector and is
exposed; do not tune or rerun CATER on these IDs.

## Rights and next-step decision

The upstream README says CATER is Apache-2.0 and describes the pre-generated
videos, while also saying its codebase builds on CLEVR. CLEVR's official page
states CC BY 4.0 for CLEVR data. The CATER archive receipt does not pin a full
archive hash or enumerate licensing for all included CLEVR-derived/generated
assets. Until the grant for this exact archive and its embedded assets is
clearly documented, retain `REVIEW_NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`.
The synthetic task is useful for temporal debugging only and cannot establish
natural video, audio, or general Omni quality.

No model was loaded, no evaluation was rerun, no GPU was used, and no source
media, checkpoint, or prior run was modified in this reconciliation. The
verified local files remain in place. Do not repeat the CATER fit or use this
exposed validation for checkpoint selection. If the task is revisited, first
resolve exact archive/asset rights and recover the original training code and
history; independently, a new unexposed evaluation cohort is required for any
quality-selection claim.

## Evidence hashes

- Local media manifest: `13cdb158d79fafb62f1e71713d1f24c7a76b5515b47f3a3ce0e6d626fd897673`
- Readout report: `EAF1F1B0F34396E2DAE048565753E21F7C705F6F377D685286FEF1A17722CA66`
- Video readout: `A3776B87154F8172FAEC463CCA95CFC61D9E25877FF43F84B0C496BEB6750E0B`
- Text-only readout: `44B3FDA44947216FFF9AFE1A904249AAB59348B792DF357F72E0633F6F9B3DF0`
- Video predictions: `D97F26E6F23C18EA95F1206E9666DAFCE28997441B0BFAEA9B399DA6FD2DE765`
- Text-only predictions: `53E00DCB7049ED74EB909A10BB314D9EAB36B59B512D707A7FCBF9C422E96AA3`

## Primary sources

- [Pinned CATER source preflight](R2_CATER_TEMPORAL_SOURCE_PREFLIGHT_20261201.md)
- [Official CATER repository](https://github.com/rohitgirdhar/CATER/tree/13a19643f1a2fb24e931df25abd74353e4f2fdcb)
- [Official CLEVR license statement](https://cs.stanford.edu/people/jcjohns/clevr/)
