# IntPhys train shard 4 integrity and four-shard identity audit — 2026-11-30

## Result and interpretation

**PASS for the publisher-pinned shard-4 archive, complete media structure, and exact four-shard source/input identity checks. This is a data-integrity result only.** It does not show that more training data improves Decision accuracy, and it does not establish independent parent-scene groups.

The shard-4 archive remained at its existing path with its original `.partial` suffix and was not renamed, extracted, or modified:

`D:\CodexArtifacts\pretrained-reuse-r2-local\intphys-fulltrain-shard4-20261129-attempt-01\downloads\train.4.tar.gz.partial`

The live transfer PID 141716 was absent before verification. The file remained 37,379,611,745 bytes with last-write time 2026-11-30 00:33:27 JST. The earlier download receipt and the fresh read-only audit agree with the official size, ETag (`"5d9bcb97-8b3ff9c61"`), and MD5 (`7d345eaa3a33d2abc4a75442eefb277a`). Fresh SHA-256 is `9ce882b7346c9c3bc3c3f999059f08b41cd834650eb493c689c63c44277f7786`.

The pinned streaming structure audit found 1,143,750 tar members, 3,750 videos and status records, and exactly 100 scene, depth, and mask frames per video (375,000 per channel). Status, complete ordered RGB, sampled raw PNG, and sampled decoded RGB pixel identities are each unique within shard 4. Every train record is `is_possible=true`.

The exact VideoPrism preprocessing audit used frames 1, 15, 29, 43, 57, 71, 85, and 100; the pinned 288-pixel preprocessing function at VideoPrism source commit `c6eba0ece3dd49a24ffc44582966997a4a59f1d8`; CPython 3.11.16; TensorFlow CPU 2.18.1; and NumPy 1.26.4. TensorFlow reported zero visible GPUs. It verified the publisher pin and matched every record against the shard-4 base identity manifest before hashing the contiguous float32 preprocessed input.

The tested repository comparison function was then applied to all four frozen identity manifests. Each has 3,750 rows. All six shard pairs have zero overlap for unqualified source ID, canonical status, full ordered RGB, sampled raw PNG sequence, sampled decoded RGB pixels, and exact normalized VideoPrism input. The identity union has 15,000 records and removes zero rows. This proves no exact duplicates under those identity definitions; source metadata still does not prove that all recordings correspond to independent parent scenes or scenarios.

## Data-quality consequence

The fourth shard adds 3,750 verified unique source/input records, but it adds **no negative Decision labels**. Combined across all four official train shards, all 15,000 labels are possible-only. Therefore this corpus cannot supervise the binary possible/impossible Decision task by itself. The predeclared four-shard D-small vs D-full comparison could measure a self-supervised next-feature representation objective, but it cannot be presented as Decision-quality evidence. The old IntPhys development diagnostic is exposed and remains near chance; it was not reopened or used here. Before spending several hours extracting all four shards for that representation comparison, the project needs a clear decision that this narrow self-supervised objective is still worth the cost relative to acquiring admitted, task-valid data with both classes and reliable independent group identities.

No development or sealed-audit data, model weights, model inference, feature extraction, fitting, calibration, or GPU was used in this audit. Existing datasets, checkpoints, runs, and PRs remain unchanged. Orbitune's live GPU process was not stopped or modified.

## Reproduction and receipts

Repository worktree: `C:\CodexWorktrees\r2-intphys-fulltrain-stream-20261128`, branch `codex/r2-intphys-fulltrain-stream-20261128`, source commit `e1e6e4e099cc85c9a08034f6fb0aa7e0e31edceb`.

Commands used the existing repository audit scripts and isolated CPU preprocessing environment. The four-shard compare script is retained with outputs under:

`D:\CodexArtifacts\pretrained-reuse-r2-local\intphys-shard4-verification-20261130-attempt-02\`

Key artifacts:

| Artifact | SHA-256 |
|---|---|
| Structure audit receipt | `1c7fa73e4d3416ccfb3ec0016d06e58cca63c1ff65476b768fc30d16a5ddad67` |
| Shard-4 raw identity manifest | `2efb35cc93712111a83b092f3297f1139a217ca10b62e7537d482c05e08a7b81` |
| Exact normalized-input receipt | `05ad0619b5c447ab0267a900eaa9aba2ef0ed3654aca64f2b8951181b8633021` |
| Shard-4 normalized-input manifest | `4994f96596f07a2dcc44a584eef9df30f8442a9c5b4d6ea78da4ef3347e60374` |
| Four-shard normalized identity comparison | `5742d6cb5879aafafeea07e10e208486082f4455b4855f235021dab3a8f3e800` |
| Four-shard comparison helper | `213cfeeb2532679e1f50c6b87ece460b1877660d1a65bfcc619f0af1c5956461` |
| Structure auditor source | `7702fc320f1fdc5c16cdf0806ac5edcfa36dbd983d3e0512b60b05dfd41e9f91` |

The comparison JSON itself records the input manifest SHA-256 values: shard 1 `f72427e4377ef16cac9b8fd2eee3ee53cad35a83ea85dd0230fdf030beb861a5`; shard 2 `3437d500e34ad14d8ce83c9fcd7ea50c9bf0775c550480584ae99f16cc257b94`; shard 3 `f51fb2ca6f989341e6d671855c8a914fb23326a25a4502e059541e5ffcddd694`; and shard 4 `4994f96596f07a2dcc44a584eef9df30f8442a9c5b4d6ea78da4ef3347e60374`.

The structure audit took 714.633 seconds (343.070 seconds hashing and 371.563 seconds scanning). The normalized identity audit took 744.295 seconds. Both were CPU-only. Focused CPU tests passed: 16 passed in 0.84 seconds (`test_compare_intphys_train_identity_manifests.py`, `test_audit_intphys_normalized_input_identity.py`, and `test_audit_intphys_train_archive_structure.py`).