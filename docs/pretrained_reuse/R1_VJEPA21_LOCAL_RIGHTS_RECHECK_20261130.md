# V-JEPA 2.1 ViT-B local and rights recheck — 2026-11-30

## Result

The existing local V-JEPA 2.1 ViT-B checkpoint still matches its pinned byte count and SHA-256. The official repository branch is still at the previously audited source commit, and the official checkpoint object remains versioned and byte-stable. No checkpoint was loaded in this recheck because the RTX 3080 is occupied by an unrelated Orbitune training process.

This does not change the rights decision: **the checkpoint remains research-only / `REVIEW` for product use**. The official repository README says the majority of V-JEPA 2 is MIT-licensed and lists V-JEPA 2.1 checkpoints, but the repository license language does not expressly grant use of this external weight file. No checkpoint-specific license or written permission was found in the current official release documentation. A stable object version is provenance, not a license.

## Verified state

| Item | Current observation |
|---|---|
| Official source revision | `204698b45b3712590f06245fbfba32d3be539812` |
| Official checkpoint URL | `https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt` |
| HEAD response | HTTP 200; 1,664,223,428 bytes |
| Last modified | `2026-03-16 09:12:19 GMT` |
| S3 version ID | `xJBU4AkoA4gv5boeC6gOA7eElzWcubxY` |
| ETag | `be0dc26f052ae6a7476714cd53176836-199` (multipart ETag; not SHA-256) |
| Local checkpoint | `C:\CodexArtifacts\pretrained-reuse-r1\vjepa2_1_vitb_dist_vitG_384.pt` |
| Local bytes / SHA-256 | 1,664,223,428 / `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d` |
| Existing runtime receipt | `C:\CodexArtifacts\pretrained-reuse-r1\vjepa21-audit.json`; SHA-256 `52047cf952dcc5c699206424c8641d86c6ad39747d904ddc582f2d932d072e8c` |
| Receipt's prior smoke | strict EMA load; 86,833,152 encoder parameters; finite image and 8-frame outputs; peak allocated CUDA memory 831,897,600 bytes |

The prior forward was a plumbing smoke, not a task evaluation. This recheck performed only a full local file hash, a remote HTTP HEAD, and a source-ref lookup. It downloaded no bytes, loaded no model, used no GPU, and changed no existing artifact.

## Decision

Retain the checkpoint in the research inventory with `license_allowed: null` and `license_status: REVIEW`. Do not package it or use it as the product encoder until a checkpoint-specific license grant or applicable written permission is documented. VideoPrism-B remains the currently admitted video feature source for existing Path A work.

## Reproduction commands

```powershell
git ls-remote https://github.com/facebookresearch/vjepa2.git refs/heads/main
curl.exe --silent --show-error --head --max-time 20 https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
Get-FileHash C:\CodexArtifacts\pretrained-reuse-r1\vjepa2_1_vitb_dist_vitG_384.pt -Algorithm SHA256
```

Official sources: [V-JEPA 2 repository README](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/README.md), [repository LICENSE](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/LICENSE), and [checkpoint distribution URL](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt).
