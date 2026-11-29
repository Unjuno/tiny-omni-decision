# IntPhys training-data coverage preflight — 2026-11-28

## Decision and scope

The prior IntPhys Path A runs used only `train.1.tar.gz` (3,750 of the
publisher's 15,000 possible-only training videos). This branch prepares a
single data-coverage experiment using all four official train shards. It does
not modify the existing 8-frame or 16-frame runs, checkpoints, caches, dev
predictions, or hidden test. The already-observed 90-scene development set
will not be evaluated again for this data-scaling experiment.

The question is limited to whether broader unique training coverage improves
the frozen-feature next-frame prediction objective on a common, source-grouped
internal validation split. It cannot establish a calibrated possible/impossible
Decision result: IntPhys training labels are positive-only, and the old dev
evaluation is already exposed.

## Source and availability audit

The official [download page](https://intphys.cognitive-ml.fr/download.html)
declares CC BY 4.0, 15,000 train scenes, four compressed train shards, and the
following published size/MD5 pairs:

| Shard | Bytes | Published MD5 | Direct URL |
| --- | ---: | --- | --- |
| train.1 | 37,016,506,106 | `3428bcf398441a489111528634530212` | `https://download-intphys.cognitive-ml.fr/train.1.tar.gz` |
| train.2 | 37,111,037,048 | `47dc1c3578e079584f4e3b5b8ab8304b` | `https://download-intphys.cognitive-ml.fr/train.2.tar.gz` |
| train.3 | 37,146,175,637 | `389782958ad058f7a7e1db2b07748259` | `https://download-intphys.cognitive-ml.fr/train.3.tar.gz` |
| train.4 | 37,379,611,745 | `7d345eaa3a33d2abc4a75442eefb277a` | `https://download-intphys.cognitive-ml.fr/train.4.tar.gz` |

A read-only HTTP `HEAD` check against each official URL on 2026-11-28 returned
200, the exact published Content-Length, `Accept-Ranges: bytes`, and these
ETags:

| Shard | Observed ETag | Last-Modified |
| --- | --- | --- |
| train.1 | `"5d9bc2aa-89e5b0efa"` | 2019-10-07 22:56:42 GMT |
| train.2 | `"5d9bc78d-8a3fd7c78"` | 2019-10-07 23:17:33 GMT |
| train.3 | `"5d9bc99a-8a615a895"` | 2019-10-07 23:26:18 GMT |
| train.4 | `"5d9bcb97-8b3ff9c61"` | 2019-10-07 23:34:47 GMT |

The first shard is already locally pinned and hashed (SHA-256
`5f4ce9b2240bdbd57e32ed2d8315300314d30572f39adb0d9e58afa3b27da83a`). Shards
2–4 have not been downloaded or opened. Their combined compressed size is
111,636,824,430 bytes; C: currently has about 61.0 GiB free, so all raw shards
cannot coexist locally. Process each new archive one at a time, verify its
published MD5 and computed SHA-256, preserve the complete derived feature cache
and receipt, then remove only that newly downloaded temporary archive before
fetching the next. The pre-existing train.1 archive and all earlier experiment
artifacts remain untouched. Feature caches and run receipts stay outside Git.

Before full transfer, three bounded 64 MiB HTTP Range requests were measured
against shards 2, 3, and 4. All returned HTTP 206 with the expected byte range,
file length, and ETag; the temporary fragments were SHA-256 hashed and then
removed. Measured rates were 3.246, 3.260, and 1.222 MB/s (mean 2.576 MB/s,
range 1.222–3.260 MB/s). This projects 111.6 GB at the observed mean to about
12.04 hours of transfer. The receipt is outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2-local/intphys-full-train-coverage-20261128-attempt-01/bandwidth-samples/speed-test-receipt.json`.
These short samples do not establish sustained throughput or reliability.

## Data-scaling comparison frozen before acquisition

Use all four shards and the same VideoPrism-B revision, checkpoint, 8-frame
sampling policy, 768-wide per-frame pooled features, 64-wide causal LSTM, and
seed 17. The 8-frame path is the reference because the previously completed
16-frame comparison did not reliably improve the task diagnostic; frame count
will remain fixed here.

1. Extract every official train video, preserving the 100-frame status and
   channel completeness checks plus status, full-RGB, and normalized-input
   identity hashes.
2. Globally group identities across all four shards before making one
   deterministic 80/20 split. Never trust shard-local splits to detect a
   cross-shard duplicate. Require zero cross-split overlap for sample IDs,
   status hashes, full ordered RGB hashes, sampled-input hashes, and groups.
3. From each global train/validation identity group, choose one representative
   video by lexicographically smallest qualified sample ID. Report how many
   duplicate rows were excluded. Use that same unique-group validation set for
   both comparisons. Candidate `D-small` uses exactly 3,004 unique training
   groups selected by the predeclared SHA-256 rank; `D-full` uses every unique
   training group. This compares a one-shard-sized unique sample against the
   full training coverage without selecting examples by label or model score.
4. Hold the predictor, seed, AdamW settings (`lr=1e-3`, `weight_decay=1e-4`),
   batch size 64, and optimizer budget at 3,901 updates for both candidates.
   This matches the update count of the existing corrected 8-frame fit while
   varying unique data coverage. Record every validation checkpoint and retain
   both the minimum-validation-loss and terminal checkpoints.
5. Compare only on the common internal validation set. Do not reopen or rescore
   the already-observed IntPhys dev set, the Physical Concepts probe, or any
   hidden/sealed test. Treat next-feature cosine loss as a representation
   objective, not decision accuracy or a calibrated probability.

The fixed-update comparison runner is
`scripts/run_intphys_data_coverage_comparison.py`; it saves best and terminal
checkpoints, all fixed validation points, train-stream and fixed-train-monitor
losses, validation per-example errors, unique-example consumption, and hashes.
It checks that repeated media identities stay in one global group, then uses
one deterministic representative per group for training and validation. Its
CPU smoke tests do not load the large VideoPrism checkpoint.

## Resource gate

The previous 16-frame extraction needed 10,563.6 seconds for one 3,750-video
shard on the local JAX CPU path (peak process working set 4.16 GB). The 8-frame
dev run measured 1.164-second median and 1.230-second p95 forward time per
video; this is not a full-shard throughput guarantee. A linear projection for
15,000 videos is about 4.9 hours of model forward time before archive hashing,
PNG parsing, and I/O. The active RTX 3080 process belongs to the separate
Orbitune job; this pipeline remains CPU-only and will not stop or alter it.
Feature extraction starts only with at least 6.5 GiB of available host RAM
(the prior 4.16 GB peak plus a reserve). No cloud or paid compute is planned.

## Existing evidence retained

- The corrected 8-frame run used 3,004 train / 746 validation videos and
  selected epoch 81. Its fixed dev diagnostic was near chance (Accuracy 0.500,
  AUC 0.492) on 360 videos / 90 scene groups.
- The 16-frame run held those records and settings fixed, but had worse
  validation cosine loss and no reliable dev improvement. Its input-collision
  count decreased from 9/90 scenes to 0/90; the quality change was uncertain.
- Both dev results remain exposed development evidence. Neither can serve as a
  blind estimate for this expanded-data experiment.

## 2026-11-28 shard-2 transfer verification follow-up

The pre-existing `train.2.tar.gz.partial` was found at the exact pinned size
(37,111,037,048 bytes) after the recorded curl process had exited. The
monitor receipt marked the transfer complete but explicitly had
`hash_verified=false`; no extraction or fitting was started. Rather than
discarding or redownloading it, the existing fail-closed downloader was run
against the pinned publisher ETag (`"5d9bc78d-8a3fd7c78"`). Because the file
already matched the pinned size, it made zero HTTP requests and verified the
entire local archive:

- Publisher-pinned MD5: `47dc1c3578e079584f4e3b5b8ab8304b` (pass).
- Computed SHA-256: `0085060c9e2cb8143c7ee5f5c7866d8d2e5b70a0cb208e265ae1f1812210a257`.
- Result: 37,111,037,048 bytes, 0 network responses; local full-file hashing
  completed successfully.

The verified archive remains at the same `.partial` path to preserve the
existing artifact layout; the suffix is historical and does not indicate
unverified bytes after this receipt. No tar members have been inspected or
extracted, no features/model were produced, and no GPU was used. This closes
only the transfer-integrity gate for shard 2. It does not make the planned
four-shard comparison complete: shards 3 and 4 remain absent, and the global
four-shard identity split and coverage fit have not run. The RTX 3080 remains
owned by the unrelated Orbitune process; C: has approximately 24.6 GiB free
after hashing.

The broad-coverage plan also needs its resource decision updated before model
work: the initial preflight assumed all four compressed shards could be
processed one at a time with the 20 GiB disk reserve, but the current free
space cannot hold even one additional ~37 GiB shard under that reserve. Do not
start shards 3 or 4 until an authorized storage plan or a lower-footprint
streaming design is reviewed. Existing source archives, features, checkpoints,
predictions, validation/dev artifacts, and other branches remain unchanged.

## 2026-11-28 shard-2 content-structure audit

Because data validity is the main open question, the pinned shard was streamed
through Python's gzip-tar reader without GPU/model loading or extracting media
to a second directory. The new reusable command
`python -m scripts.audit_intphys_train_archive_structure --archive <path> --shard-number 2 --output <new-path>`
first recomputes the complete archive MD5/SHA-256, then rejects unsafe paths,
duplicate or non-contiguous video records, malformed/non-possible status
metadata, duplicate frames, missing frames, and unexpected tar entries.
It records only aggregate counts and a sorted sample-ID hash.

Observed for train shard 2:

| Check | Result |
|---|---:|
| Publisher-pinned size / MD5 | 37,111,037,048 bytes / `47dc1c3578e079584f4e3b5b8ab8304b` — pass |
| SHA-256 | `0085060c9e2cb8143c7ee5f5c7866d8d2e5b70a0cb208e265ae1f1812210a257` |
| Tar members | 1,143,750 |
| Videos and status records | 3,750 / 3,750 |
| Scene / depth / mask frames | 375,000 / 375,000 / 375,000 |
| Videos with exactly frames 1–100 in every channel | 3,750 / 3,750 |
| Unique canonical status records | 3,750 |
| Train status labels | All `is_possible=true`, as expected for this positive-only shard |

The audit took 78.81 seconds for archive hashing and 171.35 seconds for the
tar structure scan (250.16 seconds total). No validation or sealed data was
opened. It verifies archive and record completeness, not RGB semantic
observability, label correctness, scene independence, or cross-shard
duplication. The raw archive remains unchanged. The aggregate receipt is
outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\intphys-full-train-coverage-20261128-attempt-01\shard2-structure-audit-repro-02\structure-audit.json`
with SHA-256
`65dad18432892c5845648a09a20619f60c0b9562b83c0cc181f867dff34770b3`.
The script SHA-256 for this run was
`0d5ebe16c63336d75ee29550e3e6e68ef66d6a236e932035fa83575964740aee`.

The R2 comparison is still not ready to fit: shard 1 has an existing verified
feature cache, shard 2 now has verified source bytes and structure, but shards
3–4 and a four-shard global identity split are missing. Do not substitute a
two-shard or shard-local model comparison for the frozen four-shard protocol.

## 2026-11-28 cross-shard identity check and storage recheck

The new shard-2 identity manifest hashes each status record and the ordered
SHA-256 digests of all 100 original RGB frame payloads per video. Comparing it
with the existing shard-1 frozen-feature identity columns found:

| Identity check, shard 1 vs. shard 2 | Overlap |
|---|---:|
| Unqualified source IDs | 0 |
| Canonical status hashes | 0 |
| Full ordered RGB sequence hashes | 0 |
| Records removed by unioning those identities | 0 of 7,500 |

This supports no exact duplicate across these two shards under those three
identities. The exact normalized 8-frame VideoPrism input hash was not computed
for shard 2, so that identity class remains unchecked; this is not yet a full
global split proof and says nothing about shards 3–4. No evaluation data,
model, or GPU was used. Identity manifest SHA-256 is
`3c055f26ab854ec671ee64fcbe256d873e39e8d419c18f2b7bf78f3d93fc06bf`; the
cross-shard comparison receipt SHA-256 is
`c4662392bece306e650742fb22ec0bd2f80e5fb511ef64494cf46d4cfc80ee1c`.
Both artifacts are outside Git under
`C:\CodexArtifacts\pretrained-reuse-r2-local\intphys-full-train-coverage-20261128-attempt-01\shard2-cross-shard-identity-attempt-01\`.
The identity-extraction script SHA-256 is
`7ae1fe249e7e0f92a744328bf698d50a6268254e5d1cfc25e63ce68d6642eae3`; the
reusable cross-shard comparison script SHA-256 is
`69b1ee82dcd958769ca3031100af5b779f7589f0ebd436bca387bc1709b7704d`.

Live storage/runtime recheck: C: has 26.43 GB free; D: is a healthy,
USB-connected Buffalo NTFS disk with 333.81 GB free; host memory is 33.29 GiB
total / 3.91 GiB free, below the predeclared 6.5 GiB feature-extraction gate.
The RTX 3080 Laptop reports 8,270 MiB used and 99% utilization by the existing
Orbitune process. It was not stopped or modified. Shards 3–4 total
74,525,787,382 bytes (69.42 GiB); D: has enough free space to retain both and
the 20 GiB reserve while keeping derived feature caches on C:. Because D: is
an external USB volume and the user's preference is to keep artifacts on C:
where possible, no data was written to D: in this recheck. Await explicit
approval before storing the new source archives there. The three earlier
64-MiB transfer samples imply an approximately 8.0-hour mean estimate (6.4–
16.9 hours over the observed rate range); sustained throughput is unknown.

The exact normalized-input identity remains open because the current Python
3.11.9 environment does not have TensorFlow. A separate CPU-only preprocessing
smoke failed immediately with `ModuleNotFoundError: No module named
'tensorflow'`; CUDA was disabled, no packages were installed, and no model was
loaded. The previously recorded shard-1 feature run used Python 3.11.16 and
TensorFlow 2.18.1, but that exact interpreter/environment has not yet been
located in this session. Do not substitute another resize implementation or
claim normalized-input identity equivalence. Resume this check only with the
same pinned TensorFlow preprocessing path, or mark the missing identity gate
explicitly if that environment cannot be recovered.

## 2026-11-28 sampled decoded-pixel identity follow-up

Because the pinned TensorFlow preprocessing runtime was still unavailable, a
strictly weaker intermediate check was added without substituting another
resize/preprocessing implementation. The CPU-only archive audit hashes the
raw PNG payloads and Pillow-decoded RGB pixels at the same eight uniformly
sampled frame numbers (1, 15, 29, 43, 57, 71, 85, 100) for each video. It also
reverified both publisher MD5 pins and complete archive structure while
streaming all tar members. No archive was modified or extracted; no validation
or sealed data, model, or GPU was used.

| Identity check, shard 1 vs. shard 2 | Overlap |
|---|---:|
| Unqualified source IDs | 0 |
| Canonical status hashes | 0 |
| Full ordered RGB sequence hashes (100 frames) | 0 |
| Ordered sampled raw PNG payload hashes (8 frames) | 0 |
| Ordered sampled decoded RGB pixel hashes (8 frames) | 0 |
| Records removed by unioning all available identities | 0 of 7,500 |

Both shards contained 3,750 videos, 375,000 frames per channel, and 3,750
unique values in each within-shard identity column. The exact normalized
VideoPrism input identity is still uncomputed: equal decoded source pixels
would prove equality after deterministic preprocessing, but zero sampled-pixel
matches cannot rule out distinct source pixels collapsing to the same resized
tensor. Thus the normalized-input identity gate remains open, and this result
does not establish independence for shards 3–4 or a complete global split.

Audit receipts and hashes (all outputs outside Git):

| Artifact | SHA-256 |
|---|---|
| Shard 1 identity manifest | `c97ac7fc94e29e529fbc6583c08e4d359cbbd035cd247a44d2d879cc15aeae4a` |
| Shard 1 receipt | `8a2931771233a8a8da9dc6fd361174e9bee6a986c74120491caab6daaea16b41` |
| Shard 2 identity manifest | `2940ef869b990941d93640f0b97cd332d22d4c5972e9aef0287b337e1b141b0f` |
| Shard 2 receipt | `1cf806f418cec9fbb80e1c13a17c41c8dad5c05306f28fe1fdec82702ca72361` |
| Cross-shard comparison | `ce5f8a614223c13dc1187ed391d799603d82bf94120032b0ebe85695cbb41483` |

Output directory:
`C:\CodexArtifacts\pretrained-reuse-r2-local\sampled-pixel-audit-20261128-attempt-01\`.
The comparison was replayed with the final validator in
`C:\CodexArtifacts\pretrained-reuse-r2-local\sampled-pixel-audit-20261128-attempt-02\`; its receipt hash is unchanged.
The reusable audit script SHA-256 is
`47deedf0fc1645bf100a79d83df60543a2e79aacd579aefb0a300630b6a814dd`; the
comparison script SHA-256 is
`bab01656375651bcbdfd5e7733eaecd144621906a690a14e5c5ed122205f8b41`.
Focused tests pass with the project `dev` extra; Pillow 11.3.0 decoded the
sampled PNGs. This installed only the locked CPU development dependencies in
the isolated worktree environment, not TensorFlow or model/GPU dependencies.
Free RAM after both scans was 3.99 GiB; C: had 24.34 GiB free. No changes were
made to existing source archives, feature caches, checkpoints, or runs.

## 2026-11-28 exact normalized-input identity follow-up

The recorded feature-extraction environment was recovered from the shard-1
receipt: CPython 3.11.16, TensorFlow 2.18.1 (`tensorflow_cpu` distribution),
and NumPy 1.26.4. A new isolated CPU-only environment was created under
`C:\CodexArtifacts\pretrained-reuse-r2-local\tensorflow-preprocess-runtime-20261128-attempt-01\.venv`;
the installed package freeze is preserved beside it. The audit calls the same
`_preprocess` function from VideoPrism source commit
`c6eba0ece3dd49a24ffc44582966997a4a59f1d8`, uses TensorFlow `decode_png`,
the original frame positions 1, 15, 29, 43, 57, 71, 85, 100, and hashes the
contiguous float32 tensor bytes. It verifies publisher pins, complete 100-frame
channel structure, status identities, and full RGB sequence identities against
the already saved manifests. No model weights were loaded and TensorFlow
reported zero visible GPUs.

| Exact normalized identity check, shard 1 vs. shard 2 | Result |
|---|---:|
| Videos / identity rows in each shard | 3,750 / 3,750 |
| Exact normalized VideoPrism input hash overlap | 0 |
| Source-ID, status, full RGB, sampled PNG, decoded-pixel overlaps | 0 each |
| Global identity groups after union | 7,500 |
| Records removed by deduplication | 0 |

Both archives again matched their pinned MD5 and SHA-256 values; each yielded
1,143,750 tar members. The exact normalized-input identity class is now checked
for these two shards. The four-shard global identity split is still incomplete
because shards 3–4 have not been acquired or audited; no conclusion is made
about those absent records.

Runtime/outputs (all outside Git):

| Artifact | SHA-256 |
|---|---|
| Shard 1 normalized identity manifest | `f72427e4377ef16cac9b8fd2eee3ee53cad35a83ea85dd0230fdf030beb861a5` |
| Shard 1 receipt | `3907d590d0d340db67736ca7630dd38dcc64e927fc16cf695180ffb416794013` |
| Shard 2 normalized identity manifest | `3437d500e34ad14d8ce83c9fcd7ea50c9bf0775c550480584ae99f16cc257b94` |
| Shard 2 receipt | `b786cf9330108e01d2e06c1f7741c8e1c978be4ebb444b6943c5a9433b657bd9` |
| Final cross-shard comparison | `18e4900c2bb661ebc65790862e7c0fd128fcd6946738367983defd5c05fee6c8` |
| 38-line runtime package freeze | `e7ce77d47cda7b450f0a8b1e403feb0e5294efa41cc544b36edfe9450c6c9c1f` |

Normalized manifests/receipts are in
`C:\CodexArtifacts\pretrained-reuse-r2-local\tensorflow-preprocess-runtime-20261128-attempt-01\`;
the final comparison is in
`C:\CodexArtifacts\pretrained-reuse-r2-local\tensorflow-preprocess-runtime-20261128-attempt-03\`.
The audit script SHA-256 is
`7702fc320f1fdc5c16cdf0806ac5edcfa36dbd983d3e0512b60b05dfd41e9f91`; the
comparison script SHA-256 is
`c23a0677bde4e94c8752116b7d968d305790576cb3f838cabc10acb32c9a971e`.
The comparison recorded `normalized_sampled_input_identity_compared=true` and
`validation_or_sealed_data_accessed=false`.

Invocation (the two shards used the matching `--shard-number`, archive, base
manifest and output filenames):

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:TF_CPP_MIN_LOG_LEVEL = '2'
& 'C:\CodexArtifacts\pretrained-reuse-r2-local\tensorflow-preprocess-runtime-20261128-attempt-01\.venv\Scripts\python.exe' `
  -m scripts.audit_intphys_normalized_input_identity `
  --archive <pinned-train-shard-archive> `
  --base-identity-manifest <verified-sampled-pixel-identity-jsonl> `
  --shard-number <1-or-2> `
  --identity-output <new-normalized-identity-jsonl> `
  --receipt-output <new-receipt-json>
```

Storage changed during this work: C: went from about 24.1 GiB free before the
TensorFlow audit to 12.12 GiB at the last check. The audit created only its
small manifests/receipts and a CPU runtime; the cause of the additional free
space drop is unknown. No cleanup or further large data operation was done.
The predeclared 20-GiB reserve is not currently met, so shard 3–4 acquisition
and full-corpus extraction remain paused pending storage recovery. No data was
written to D:.

## 2026-11-29 shard-3 transfer progress

The preceding storage snapshot is historical. At 2026-11-29 03:10 JST, the
official `train.3.tar.gz` download was running from the pinned publisher URL
with ETag `"5d9bc99a-8a615a895"` and expected size 37,146,175,637 bytes. The
active Python process (PID 166084; started 02:04 JST) had written
7,635,730,432 bytes (20.56%) to the new attempt path on D:. D: had 303.57 GiB
free, leaving the configured 20-GiB reserve. This is an in-progress partial:
publisher MD5, local SHA-256, archive structure, identities, and sample counts
are not yet verified. No extraction, feature generation, or model fitting has
started; no GPU was used by this transfer. Free host RAM was 4.8 GiB, below
the frozen 6.5-GiB feature-extraction gate. Next, finish the pinned download,
verify size/MD5/SHA-256, then run the read-only archive structure and identity
audits before any feature extraction or comparison.

## 2026-11-29 normalized-input identity field clarification

A read-only code-path audit confirmed that `extract_intphys_train_features.py`
uses the pinned VideoPrism `_preprocess` function and hashes the exact
contiguous normalized frame tensor consumed by the encoder. The existing cache
stored this hash under the misleading `sampled_rgb_pixels_sha256` name; the
global merge and split did use that value, but its name obscured the identity
being protected. Before extracting any new shard features, the pipeline now
also writes `normalized_input_sha256`, preserves the old column as an equal
compatibility alias, and reports zero cross-split overlap under the explicit
name. The merger accepts old shard caches only when their extraction receipt
explicitly describes the old column as the exact normalized eight-frame
VideoPrism input hash, and rejects missing or conflicting descriptions or
unequal aliases. The data-coverage runner also requires the explicit overlap
gate. No existing cache, source archive, checkpoint, or live download was
modified. Ruff passed for the affected files; focused merger/data-coverage
tests passed (12 tests). The full extraction and four-shard comparison remain
unrun until the pinned source transfer and resource gates pass.

## 2026-11-29 shard-4 transfer progress

The shard-3 archive was subsequently verified and audited; see the separate
integrity report and manifest. The pinned shard-4 transfer began at 13:14:23
JST using publisher ETag `"5d9bcb97-8b3ff9c61"`, the resumable downloader,
and a 20-GiB free-space reserve. At 13:25:57 JST the active downloader had
written 1,060,110,336 of 37,379,611,745 bytes (2.836%) to the unique attempt
path on D:. A 45-second interval sample measured 0.652 MB/s; earlier short
samples varied, so this is not a reliable ETA. D: had about 283.8 GiB free on
the subsequent check. The partial is not yet verified: no final MD5/SHA-256,
archive structure, or cross-shard identity result exists for shard 4. No
archive extraction, feature generation, model fitting, validation/sealed-data
access, or GPU use has occurred in this step. The separate RTX process was not
interrupted. Continue by letting the existing transfer finish, then validate
publisher pins and run the already-frozen structure and exact-input identity
audits before considering feature extraction.
