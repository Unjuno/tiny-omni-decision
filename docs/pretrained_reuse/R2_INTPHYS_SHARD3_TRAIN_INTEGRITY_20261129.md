# IntPhys train shard 3 integrity and identity audit — 2026-11-29

## Result

**PASS for shard 3 archive integrity, structure, and exact sampled-input identity.** This is a train-data integrity result, not a Decision-quality measurement, a scene-independence claim, or permission to use the hidden test.

The already-downloaded publisher file was left in place under its original `.partial` name. Its size equals the pinned shard size (37,146,175,637 bytes), publisher MD5 matches (`389782958ad058f7a7e1db2b07748259`), and the computed SHA-256 is `670d26f278d4ed781e724b807dd2ae20555e37f54d47a59518c4bafee77f6028`. The former downloader PID 166084 was absent before the read-only verification; no process was stopped or restarted.

The pinned audit found 1,143,750 tar members and 3,750 videos/status records. Every video has exactly 100 scene, depth, and mask frames; each channel totals 375,000 frames. Status, full RGB sequence, sampled raw PNG sequence, and sampled decoded RGB sequence hashes are each unique across the 3,750 records. Every training label is `is_possible=true`, consistent with the publisher's positive-only training split.

Using the exact VideoPrism preprocessing implementation, 8 sampled frames per video were normalized and hashed as contiguous float32 input tensors. The fixed runtime was CPython 3.11.16, TensorFlow CPU 2.18.1, and NumPy 1.26.4; TensorFlow exposed zero GPUs. The pinned preprocessing source was VideoPrism commit `c6eba0ece3dd49a24ffc44582966997a4a59f1d8`.

## Cross-shard identity

The saved identity manifests for shards 1, 2, and 3 contain 3,750 rows each. Pairwise overlap is zero for all of these exact identities: unqualified source ID, canonical status, full ordered RGB sequence, sampled raw PNG sequence, sampled decoded RGB pixels, and normalized VideoPrism input. Global deduplication removed zero rows, leaving 11,250 unique encoded training records across the three audited shards.

This does **not** establish 11,250 independent scene/scenario groups: the source does not provide a verified parent-scene grouping in these manifests. The fourth publisher shard remains outstanding, so the predeclared four-shard coverage comparison is not ready. No features were extracted, no model was loaded or trained, and no validation, development, or sealed-audit data was read in this audit. Existing Path A results and artifacts are unchanged.

## Reproduction and receipts

The source code was pinned at `bdad1df9eed53458514cc8ebfcc305cd536fc98f` (`codex/r2-intphys-fulltrain-stream-20261128`). The structure and exact-normalized-input auditors were run from that clean worktree; the latter used the exact pinned TensorFlow preprocessing path. The existing comparison function `compare_identity_records` was called on all three manifests; the repository CLI remains limited to the original shard-1/shard-2 comparison, so the three-shard invocation was performed directly through its tested Python function API.

All large inputs and per-record manifests remain outside Git:

- Archive: `D:\CodexArtifacts\pretrained-reuse-r2-local\intphys-fulltrain-shard3-20261129-attempt-01\downloads\train.3.tar.gz.partial`
- Structure receipt SHA-256: `33c5dc9be43d55458a1f09ee7c95693ac27a1883c8e747a19b78ddeae4208975`
- Structure identity-manifest SHA-256: `325d4abd5c5a0dc44ed16607043854b6bf4dfd3bb2b698851c18ef19e32832cc`
- Exact normalized-input receipt SHA-256: `5ae393f55856b5c058f345cc3a0ea2816511159cf69ddc539ff71037ce0eb53e`
- Exact normalized-input identity-manifest SHA-256: `f51fb2ca6f989341e6d671855c8a914fb23326a25a4502e059541e5ffcddd694`
- Three-shard comparison receipt SHA-256: `76afab966b6cde3a4bbd20bb0f9ba6db5c64e0660350a9172115a7fe2292eec8`

Audit elapsed wall time was 668.307 seconds for archive structure and 716.273 seconds for exact normalized-input identity. Both explicitly report no model/GPU use and no validation/sealed-data access. The independent RTX 3080 process was left untouched. No cloud compute was used.

## Data-quality consequence

This materially increases verified unique training-media coverage from 7,500 to 11,250 records, but all new shard-3 labels remain positive-only and no additional negative Decision labels were added. Do not infer that broader positive-only coverage improves possible/impossible decision quality. Continue only with the pinned shard-4/data-identity gates and the existing frozen train-only comparison protocol; preserve the exposed dev and hidden test.