# R1 local checkpoint byte recheck — 2026-11-29

## Result

Both locally present frozen checkpoints still match the expected byte length
and SHA-256 recorded in the pinned R1 inventory. This was a read-only hashing
pass; it did not load or execute either model, extract features, use the GPU, or
modify the files.

| Encoder | Pinned revision | Bytes | SHA-256 | Result |
|---|---|---:|---|---|
| Google VideoPrism-B f16/r288 | Hub `be719a406d563b66f0ac969e7c94bab8e997c81a`; source `c6eba0ece3dd49a24ffc44582966997a4a59f1d8` | 457,475,296 | `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29` | PASS |
| EfficientAT DyMN-0.4 AudioSet | source `a425fdce92572e602a1d5634799bd9f1f2efa806` | 8,086,973 | `49b0e63577021994257b3de2ac5f1686d71554b93c8149f9d2568ad5760b904e` | PASS |

The computed parameter counts remain the pinned inventory values: 114,365,184
for VideoPrism-B and 1,961,239 for EfficientAT, 116,326,423 combined. The
earlier [R1 full recheck](R1_LOCAL_CHECKPOINT_RECHECK_20261103.md) records
license evidence: Apache-2.0 for the exact VideoPrism checkpoint card/source;
MIT for EfficientAT source and a maintainer statement permitting commercial
use of its checkpoints. This pass did not revisit those external terms.

The same earlier report contains actual runtime smoke evidence, but this
recheck does not repeat that claim as a new runtime test. The separate V-JEPA
2.1 checkpoint remains `REVIEW` because its official sources still do not give
an explicit checkpoint-specific license grant; it is not used as a substitute.

## Local verification

| File | Local path | Observed bytes | Expected bytes | Observed SHA-256 | Expected SHA-256 |
|---|---|---:|---:|---|---|
| VideoPrism-B | `C:\CodexArtifacts\pretrained-reuse-r1\videoprism-base-f16r288.npz` | 457,475,296 | 457,475,296 | `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29` | same |
| EfficientAT | `C:\CodexArtifacts\pretrained-reuse-r1\efficientat-audit-v1\dymn04_as.pt` | 8,086,973 | 8,086,973 | `49b0e63577021994257b3de2ac5f1686d71554b93c8149f9d2568ad5760b904e` | same |

Source of expected values: `R1_LOCAL_CHECKPOINT_RECHECK_20261103.md` and
`R1_CANDIDATE_INVENTORY.json` in this branch. No new files were created in the
artifact directories; no feature cache, run, or checkpoint was changed.
